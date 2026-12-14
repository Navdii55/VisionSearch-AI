# Changelog

## v0.2.1 — Phase 2.1

- Added optional phrase-scoped scoring, explicit model evidence, conservative synonyms, and same-category duplicate filtering.
- Evaluated optional CLIP crop verification on CPU and CUDA, with configurable live device selection.
- Added bounded optical-flow tracking, temporal confirmation, labeled accuracy tests, and repeatable replay benchmarks.
- Prepared the initial public release candidate with model setup instructions, third-party notices, and publishing exclusions.

## Phase 2 — Live webcam detection

- Added independent webcam capture and inference workers with latest-frame buffering and query-aware stale results.
- Added live query and threshold controls, synchronized screenshot exports, session reports, and hardware benchmarks.

## Phase 1 — Static image detection

- Built the reusable Grounding DINO detector, natural-language query processing, annotation and JSON export.
- Added the image CLI, interactive mode, CPU and CUDA tests, and precision benchmarking.

## Phase 0 — Environment and checkpoint validation

- Pinned the Windows Python environment and the official Grounding DINO Tiny checkpoint.
- Validated offline smoke inference on CPU and CUDA.
