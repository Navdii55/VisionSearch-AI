from dataclasses import dataclass, replace
import logging
from threading import Lock
from time import perf_counter

from PIL import Image
from safetensors import SafetensorError
import torch

from backend.core.config import DetectionConfig
from backend.models.grounding_dino import load_model, resolve_device
from backend.models.grounding_dino.postprocessing import Detection, finalize_detections
from backend.models.grounding_dino.phrase_scoring import prompt_spans, score_phrases
from backend.services.query_processor import SearchQuery

LOGGER = logging.getLogger(__name__)


class DetectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class CudaMemory:
    allocated_peak_bytes: int
    reserved_peak_bytes: int


@dataclass(frozen=True)
class Timings:
    preprocessing_ms: float
    inference_ms: float
    postprocessing_ms: float
    total_ms: float


@dataclass(frozen=True)
class InferenceResult:
    detections: tuple[Detection, ...]
    tensor_shape_nchw: tuple[int, ...]
    timings: Timings
    cuda_memory: CudaMemory | None
    verification_ms: float | None = None


class GroundingDinoDetector:
    def __init__(self, config: DetectionConfig):
        self.config = config
        self.device = resolve_device(config.device)
        if config.precision == "amp-fp16" and (
            self.device.type != "cuda" or torch.cuda.get_device_capability(self.device)[0] < 7
        ):
            raise DetectionError("amp-fp16 requires a CUDA GPU with compute capability 7.0 or newer.")
        self._lock = Lock()
        self._loaded = None
        self.model_load_ms: float | None = None
        self.model_load_cuda_memory: CudaMemory | None = None

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _reset_peak_memory(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def _peak_memory(self) -> CudaMemory | None:
        if self.device.type == "cuda":
            return CudaMemory(
                torch.cuda.max_memory_allocated(self.device),
                torch.cuda.max_memory_reserved(self.device),
            )
        return None

    def _raise_oom(self, error, phase: str):
        raise DetectionError(
            f"{self.device} ran out of memory during {phase}. "
            "Try smaller --short-edge and --long-edge values or select --device cpu."
        ) from error

    def _load(self):
        if self._loaded is not None:
            return self._loaded
        try:
            started = perf_counter()
            self._synchronize()
            self._reset_peak_memory()
            loaded = load_model(self.device, config=self.config)
            self._synchronize()
            self.model_load_ms = (perf_counter() - started) * 1000
            self.model_load_cuda_memory = self._peak_memory()
        except torch.OutOfMemoryError as error:
            self._raise_oom(error, "model loading")
        except (ImportError, OSError, RuntimeError, SafetensorError, ValueError) as error:
            mode = "offline" if self.config.offline else "online"
            raise DetectionError(
                f"Could not load {self.config.model_id}@{self.config.model_revision} on "
                f"{self.device} in {mode} mode. Check the Safetensors checkpoint and processor "
                f"files in {self.config.cache_dir}. {error}"
            ) from error
        self._loaded = loaded
        LOGGER.info("Loaded %s on %s in %.0f ms", self.config.model_id, self.device, self.model_load_ms)
        return loaded

    def load(self):
        with self._lock:
            self._load()

    def detect(
        self, image: Image.Image, query: SearchQuery, *, resolution: tuple[int, int] | None = None,
        thresholds: tuple[float, float] | None = None,
    ) -> InferenceResult:
        config = self.config
        if resolution is not None:
            config = replace(config, short_edge=resolution[0], long_edge=resolution[1])
        if thresholds is not None:
            config = replace(config, box_threshold=thresholds[0], text_threshold=thresholds[1])
        short, long = sorted(image.size)
        if short == 0 or long > short * config.long_edge:
            raise DetectionError("Image aspect ratio is too extreme for the configured resolution. Crop the image first.")
        with self._lock:
            processor, model = self._load()
            try:
                return self._detect(image, query, config, processor, model)
            except torch.OutOfMemoryError as error:
                self._raise_oom(error, "image inference")
            except (RuntimeError, ValueError) as error:
                raise DetectionError(f"Grounding DINO inference failed on {self.device}: {error}") from error

    @torch.inference_mode()
    def _forward(self, image, query, config, processor, model):
        prompts = query.prompts()
        inputs = processor(
            images=image,
            text=[[phrase for phrase, _ in prompts]],
            size={"shortest_edge": config.short_edge, "longest_edge": config.long_edge},
            return_tensors="pt",
        )
        if inputs.input_ids.shape[-1] > model.config.max_text_len:
            raise ValueError("Tokenized query is too long. Shorten the object descriptions.")
        inputs = inputs.to(self.device)
        shape = tuple(inputs.pixel_values.shape)
        self._synchronize()
        forward_started = perf_counter()
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=config.precision == "amp-fp16"):
            outputs = model(**inputs)
        self._synchronize()
        return inputs, outputs, prompts, shape, forward_started

    def _postprocess(self, image, query, config, processor, inputs, outputs, spans=None):
        (raw,) = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids,
            threshold=config.box_threshold,
            text_threshold=config.text_threshold,
            target_sizes=[(image.height, image.width)],
        )
        if config.phrase_scoring and spans is not None:
            return score_phrases(raw, outputs.logits[0], spans, query, config, image.size)
        return finalize_detections(
            raw["boxes"].tolist(), raw["scores"].tolist(), raw["text_labels"],
            image.size, query, config,
        )

    @torch.inference_mode()
    def evaluate(self, image, query, variants):
        """Decode multiple operating points from a single model forward pass."""
        with self._lock:
            processor, model = self._load()
            inputs, outputs, prompts, _, _ = self._forward(image, query, self.config, processor, model)
            spans = prompt_spans(prompts, processor.tokenizer, inputs.input_ids[0]) if any(
                config.phrase_scoring for config in variants.values()
            ) else None
            return {name: self._postprocess(image, query, config, processor, inputs, outputs, spans)
                    for name, config in variants.items()}

    @torch.inference_mode()
    def _detect(self, image, query, config, processor, model):
        self._reset_peak_memory()
        started = perf_counter()
        inputs, outputs, prompts, shape, forward_started = self._forward(image, query, config, processor, model)
        post_started = perf_counter()
        spans = prompt_spans(prompts, processor.tokenizer, inputs.input_ids[0]) if config.phrase_scoring else None
        detections = self._postprocess(image, query, config, processor, inputs, outputs, spans)
        self._synchronize()
        finished = perf_counter()
        return InferenceResult(detections, shape, Timings(
            (forward_started - started) * 1000,
            (post_started - forward_started) * 1000,
            (finished - post_started) * 1000,
            (finished - started) * 1000,
        ), self._peak_memory())
