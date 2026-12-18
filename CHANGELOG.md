# Changelog

## v0.4.0 — Phase 4 Intelligent Search

- Added rule-based visual search for colour, image-space relationships, counting, apparent size, and exclusions.
- Added HSV colour estimates from SAM masks, conservative box fallback, and optional CLIP checks on low-confidence detections in commonly confused categories.
- Added match and reference overlays and explainable JSON results for image and webcam searches. Live spatial checks follow tracked geometry while colour evidence retains its source frame.
- Recorded successful operator webcam testing and 53 passing offline tests.

## v0.3.0 — Phases 3 and 3.1

### Phase 3

- Added optional local SAM 2.1 Tiny image and live segmentation, binary mask exports, and screenshots matched to the SAM source frame.
- Added bounded temporal propagation, session-level object IDs, mask loss checks, and conservative reacquisition through periodic Grounding DINO detection.
- Native OpenCV replay measured 1.50 SAM mask updates/s and 672 ms median mask age on the RTX 2050.

### Phase 3.1

- Added frame-aligned webcam masks using the existing optical flow between SAM 2 updates. The delayed inset remains available with `I` or `--mask-inset`.
- Warmed CUDA live models on the inference worker and enabled FP16 autocast by default for CUDA sessions launched with segmentation. Retained FP32 overrides and CPU fallback.
- Avoided duplicate SAM passes during re-detection and refreshed DINO when SAM lost an object or its bounded window closed.
- Kept screenshots aligned to exported masks and preserved detection-only mode.
- Measured 20.84 and 20.42 flow updates/s for two and three objects in headless replay, with 1.87 fresh SAM updates/s in both profiles. Peak reserved CUDA memory was 2,126 MiB.
- Recorded 45 passing offline tests and successful operator webcam testing. Broader segmentation accuracy and long-session stability remain open.

## v0.2.1 — Phase 2.1

- Added optional phrase-scoped scoring, explicit model evidence, conservative synonyms, and same-category duplicate filtering.
- Evaluated optional CLIP crop verification on CPU and CUDA, with configurable live device selection.
- Added bounded optical-flow tracking, temporal confirmation, labeled accuracy tests, and repeatable replay benchmarks.
- Documented model setup, third-party notices, and publishing exclusions.

## Phase 2 — Live webcam detection

- Added independent webcam capture and inference workers with latest-frame buffering and query-aware stale results.
- Added live query and threshold controls, synchronized screenshot exports, session reports, and hardware benchmarks.

## Phase 1 — Static image detection

- Built the reusable Grounding DINO detector, natural-language query processing, annotation and JSON export.
- Added the image CLI, interactive mode, CPU and CUDA tests, and precision benchmarking.

## Phase 0 — Environment and checkpoint validation

- Pinned the Windows Python environment and the official Grounding DINO Tiny checkpoint.
- Validated offline smoke inference on CPU and CUDA.
