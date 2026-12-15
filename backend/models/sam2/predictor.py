from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from math import isfinite

import numpy as np
import torch
from huggingface_hub import snapshot_download

from backend.core.device import resolve_device
from backend.models.sam2.config import MODEL_FILES, MODEL_ID, MODEL_REVISION, Sam2Settings


class Sam2Error(RuntimeError):
    pass


@dataclass(frozen=True)
class Mask:
    data: np.ndarray
    box: tuple[int, int, int, int]
    area: int
    score: float | None


@dataclass(frozen=True)
class MaskBatch:
    masks: tuple[Mask | None, ...]
    latency_ms: float
    allocated: int | None
    reserved: int | None


def prompts_for(boxes, size):
    w, h = size
    prompts = []
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        if not all(map(isfinite, (x1, y1, x2, y2))):
            continue
        box = (max(0., x1), max(0., y1), min(float(w), x2), min(float(h), y2))
        if box[2] > box[0] and box[3] > box[1]:
            prompts.append((index, box))
    return prompts


def make_mask(data, size, score=None):
    if data.shape != (size[1], size[0]) or not np.isfinite(data).all():
        raise Sam2Error("SAM 2 returned an invalid mask or dimensions.")
    data = np.asarray(data > 0, dtype=bool)
    ys, xs = np.nonzero(data)
    if not xs.size:
        return None
    data.setflags(write=False)
    return Mask(data, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                int(xs.size), float(score) if score is not None and isfinite(score) else None)


class Sam2Predictor:
    def __init__(self, settings: Sam2Settings, *, video=False):
        self.settings = settings
        self.device = resolve_device(settings.device)
        if settings.precision != "fp32" and self.device.type != "cuda":
            raise ValueError("SAM FP16 autocast requires CUDA.")
        self.video = video
        self.model = self.processor = self.session = None
        self.frame_count = 0
        self.size = None
        self.load_ms = None
        self.failure = None

    def load(self):
        if self.failure:
            raise Sam2Error(self.failure)
        if self.model is None:
            from transformers import Sam2Config, Sam2Model, Sam2Processor, Sam2VideoModel, Sam2VideoProcessor
            started = perf_counter()
            try:
                directory = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                                                  cache_dir=self.settings.cache_dir, local_files_only=True, token=False))
                if not all((directory / name).is_file() for name in MODEL_FILES):
                    raise OSError("The pinned model snapshot is incomplete.")
                options = {"local_files_only": True}
                if self.video:
                    processor = Sam2VideoProcessor.from_pretrained(directory, **options)
                    model = Sam2VideoModel.from_pretrained(directory, use_safetensors=True, **options)
                else:
                    processor = Sam2Processor.from_pretrained(directory, **options)
                    config = Sam2Config.from_dict(Sam2VideoModel.config_class.from_pretrained(directory, **options).to_dict())
                    model, info = Sam2Model.from_pretrained(directory, config=config, use_safetensors=True,
                                                          output_loading_info=True, **options)
                    if info["missing_keys"] or info["mismatched_keys"]:
                        raise Sam2Error(f"Image predictor checkpoint mismatch: {info['missing_keys']}, {info['mismatched_keys']}")
                model.to("cpu" if self.settings.offload else self.device).eval()
                self.processor, self.model = processor, model
                self.load_ms = (perf_counter() - started) * 1000
            except (OSError, ValueError, RuntimeError) as error:
                if isinstance(error, torch.OutOfMemoryError):
                    self.failure = "SAM 2 load exhausted CUDA memory. Use --sam-device cpu."
                    raise Sam2Error(self.failure) from error
                raise Sam2Error(f"Cannot load pinned SAM 2.1 Tiny. Run python -m scripts.download_models --sam2. {error}") from error

    def reset(self):
        if self.session is not None:
            self.session.reset_inference_session()
        self.session = self.size = None
        self.frame_count = 0

    def close(self):
        self.reset()
        self.model = self.processor = None

    def _run(self, operation):
        started = perf_counter()
        gpu = self.device.type == "cuda"
        self.load()
        try:
            if gpu:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            if self.settings.offload:
                self.model.to(self.device)
            with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.float16,
                                                        enabled=self.settings.precision == "amp-fp16"):
                masks = operation()
            if gpu:
                torch.cuda.synchronize(self.device)
            allocated = torch.cuda.max_memory_allocated(self.device) if gpu else None
            reserved = torch.cuda.max_memory_reserved(self.device) if gpu else None
        except torch.OutOfMemoryError as error:
            self.close()
            self.failure = "SAM 2 exhausted CUDA memory. Use --sam-device cpu or reduce --max-objects."
            raise Sam2Error(self.failure) from error
        except (OSError, RuntimeError, ValueError) as error:
            raise Sam2Error(f"SAM 2 inference failed on {self.device}: {error}") from error
        finally:
            if self.settings.offload and self.model is not None:
                self.model.to("cpu")
        return MaskBatch(tuple(masks), (perf_counter() - started) * 1000, allocated, reserved)

    def image(self, image, boxes):
        boxes = tuple(boxes)
        prompts = prompts_for(boxes, image.size)[:self.settings.max_objects]
        if not prompts:
            return MaskBatch((None,) * len(boxes), 0., None, None)

        def predict():
            inputs = self.processor(images=image, input_boxes=[[list(box) for _, box in prompts]],
                                    return_tensors="pt").to(self.device)
            outputs = self.model(**inputs, multimask_output=False)
            masks = self.processor.post_process_masks(outputs.pred_masks.float(), inputs.original_sizes)[0]
            result = [None] * len(boxes)
            for (index, _), mask, score in zip(prompts, masks, outputs.iou_scores[0], strict=True):
                result[index] = make_mask(mask[0].cpu().numpy(), image.size, score[0].item())
            return result
        return self._run(predict)

    def stream(self, image, boxes=None):
        if boxes is not None:
            self.reset()
            prompts = prompts_for(tuple(boxes), image.size)
            if not prompts or len(prompts) != len(boxes) or len(prompts) > self.settings.max_objects:
                raise ValueError("Video seeding requires valid boxes within the active object limit.")
        elif not self.session_active or self.size != image.size:
            raise ValueError("Reset and seed SAM 2 before propagating into this frame.")

        def predict():
            inputs = self.processor(images=image, device=self.device, return_tensors="pt")
            if boxes is not None:
                self.session = self.processor.init_video_session(
                    inference_device=self.device, inference_state_device="cpu",
                    video_storage_device="cpu", max_vision_features_cache_size=1)
                self.size = image.size
                self.processor.add_inputs_to_inference_session(
                    self.session, frame_idx=0, obj_ids=list(range(len(prompts))),
                    input_boxes=[[list(box) for _, box in prompts]], original_size=inputs.original_sizes[0])
            outputs = self.model(inference_session=self.session, frame=inputs.pixel_values[0])
            masks = self.processor.post_process_masks([outputs.pred_masks.float()], inputs.original_sizes)[0]
            self.frame_count += 1
            return [make_mask(mask[0].cpu().numpy(), image.size) for mask in masks]

        return self._run(predict)

    @property
    def session_active(self):
        return self.session is not None and self.frame_count < self.settings.history
