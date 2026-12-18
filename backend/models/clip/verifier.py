from dataclasses import replace
from math import ceil, floor
from time import perf_counter

import torch
from torch.nn.functional import normalize

from backend.models.grounding_dino.detector import CudaMemory, DetectionError
from backend.models.grounding_dino.postprocessing import Verification
from backend.services.query_processor import category_key

CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
COMPETITORS = ("smartphone", "water bottle", "laptop", "person", "keyboard",
               "computer mouse", "pen", "backpack", "remote control", "cat", "background without an object")
MAX_CROPS = 8
AMBIGUOUS_CLASSES = {"smartphone", "remote control", "water bottle", "bottle", "cup", "laptop", "monitor"}


def classify_crop(candidate, scores, *, floor_score=.22, margin=.018):
    expected = scores.get(candidate)
    if expected is None or len(scores) < 2:
        return Verification("uncertain")
    competing = max((name for name in scores if name != candidate), key=scores.__getitem__)
    alternative = scores[competing]
    winner = candidate if expected >= alternative else competing
    if max(expected, alternative) < floor_score or abs(expected - alternative) < margin:
        state = "uncertain"
    elif winner != candidate:
        state = "rejected"
    else:
        state = "verified"
    return Verification(state, winner, expected, alternative)


class ClipVerifier:
    def __init__(self, cache_dir, device):
        self.cache_dir = cache_dir
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise DetectionError("CLIP CUDA verification requires a CUDA device.")
        self._loaded = None
        self._text_cache = None

    def load(self):
        if self._loaded:
            return self._loaded
        from huggingface_hub import snapshot_download
        from transformers import CLIPModel, CLIPProcessor

        try:
            directory = snapshot_download(CLIP_ID, revision=CLIP_REVISION, cache_dir=self.cache_dir,
                                          local_files_only=True, token=False)
            processor = CLIPProcessor.from_pretrained(directory, local_files_only=True)
            model = CLIPModel.from_pretrained(directory, local_files_only=True, weights_only=True).to(self.device).eval()
        except (OSError, ValueError, RuntimeError) as error:
            raise DetectionError(f"Could not load the pinned local CLIP checkpoint on {self.device}: {error}") from error
        self._loaded = processor, model
        return self._loaded

    @torch.inference_mode()
    def verify(self, image, query, result, *, ambiguous_only=False):
        eligible = [index for index, row in enumerate(result.detections)
                    if not ambiguous_only or (
                        category_key(row.search_phrase or row.label) in AMBIGUOUS_CLASSES
                        and row.matching_score < .65
                    )][:MAX_CROPS]
        if not eligible:
            return replace(result, verification_ms=0.)
        started = perf_counter()
        processor, model = self.load()
        requested = {category_key(phrase): None for phrase in query.phrases}
        choices = [name for name in COMPETITORS if not (name == "water bottle" and "bottle" in requested)]
        if ambiguous_only:
            choices.extend(("monitor", "cup", "jar"))
        categories = tuple(dict.fromkeys([*requested, *choices]))
        try:
            if not self._text_cache or self._text_cache[0] != categories:
                text = processor.tokenizer([f"a photo of a {name}" for name in categories],
                                           padding=True, truncation=True, return_tensors="pt").to(self.device)
                self._text_cache = categories, normalize(model.get_text_features(**text), dim=-1)
            embeddings = self._text_cache[1]
            verified = []
            for index, detection in enumerate(result.detections):
                candidate = category_key(detection.search_phrase or detection.label)
                verdict = None if ambiguous_only and index not in eligible else Verification("uncertain")
                if index in eligible and candidate in categories:
                    left, top, right, bottom = detection.box_xyxy
                    crop = image.crop((floor(left), floor(top), ceil(right), ceil(bottom)))
                    if min(crop.size) >= 8:
                        pixels = processor.image_processor(images=crop, return_tensors="pt").to(self.device)
                        features = normalize(model.get_image_features(**pixels), dim=-1)
                        values = (embeddings @ features[0]).tolist()
                        verdict = classify_crop(candidate, dict(zip(categories, values, strict=True)))
                verified.append(replace(detection, verification=verdict))
        except torch.OutOfMemoryError as error:
            raise DetectionError("CLIP verification ran out of CUDA memory. Use --clip-device cpu or omit CLIP.") from error
        memory = result.cuda_memory
        if self.device.type == "cuda":
            memory = CudaMemory(torch.cuda.max_memory_allocated(self.device),
                                torch.cuda.max_memory_reserved(self.device))
        return replace(result, detections=tuple(verified), cuda_memory=memory,
                       verification_ms=(perf_counter() - started) * 1000)
