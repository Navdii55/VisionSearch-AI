from dataclasses import dataclass
import re

import torch

from backend.models.grounding_dino.postprocessing import ModelEvidence, finalize_detections


@dataclass(frozen=True)
class PromptSpan:
    requested: str
    word_tokens: tuple[tuple[int, ...], ...]


def prompt_spans(prompts, tokenizer, input_ids):
    text = ". ".join(phrase for phrase, _ in prompts) + "."
    encoding = tokenizer(text, return_special_tokens_mask=True)
    if encoding.input_ids != input_ids.tolist():
        raise ValueError("Prompt token offsets do not match the Grounding DINO input.")
    spans = []
    positions = [index for index, is_special in enumerate(encoding.special_tokens_mask) if not is_special]
    start = 0
    for phrase, requested in prompts:
        words = []
        for word in re.finditer(r"\w+", phrase):
            if word[0] in {"a", "an", "the"}:
                continue
            left, right = start + word.start(), start + word.end()
            # Grounding DINO uses BERT WordPiece, where punctuation and whitespace
            # delimit each complete word. Prefix counts work with its slow tokenizer.
            indices = tuple(positions[len(tokenizer.tokenize(text[:left])):len(tokenizer.tokenize(text[:right]))])
            if indices:
                words.append(indices)
        if words:
            spans.append(PromptSpan(requested, tuple(words)))
        start += len(phrase) + 2
    return spans


def score_phrases(raw, logits, spans, query, config, size):
    probabilities = logits.sigmoid()
    raw_indices = torch.where(probabilities.amax(dim=-1) > config.box_threshold)[0]
    selected = probabilities[raw_indices].tolist()
    if len(selected) != len(raw["text_labels"]):
        raise ValueError("Grounding DINO query indices did not align with the returned boxes.")
    kept_boxes, kept_scores, kept_labels, evidence = [], [], [], []
    for model_index, box, score, label, row in zip(
        raw_indices.tolist(), raw["boxes"].tolist(), raw["scores"].tolist(),
        raw["text_labels"], selected, strict=True,
    ):
        scores = {}
        for span in spans:
            words = [max(row[index] for index in indices) for indices in span.word_tokens]
            if min(words) > config.text_threshold and max(words) > config.box_threshold:
                candidate = (sum(words) / len(words), max(words))
                scores[span.requested] = max(scores.get(span.requested, (0., 0.)), candidate)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked or (len(ranked) > 1 and ranked[0][1][0] - ranked[1][1][0] < .04):
            continue
        requested, (_, peak) = ranked[0]
        kept_boxes.append(box)
        kept_scores.append(peak)
        kept_labels.append(requested)
        evidence.append(ModelEvidence(model_index, label, score))
    return finalize_detections(kept_boxes, kept_scores, kept_labels, size, query, config, evidence=evidence)
