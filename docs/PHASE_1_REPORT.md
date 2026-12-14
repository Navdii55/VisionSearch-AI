# VisionSearch AI Phase 1 report

Paths under `outputs/` refer to locally generated artifacts excluded from the public repository.

Phase 1 uses the validated Windows Python 3.12.10 environment, PyTorch 2.8.0+cu126, Transformers 4.57.1, and the existing Grounding DINO Tiny Safetensors snapshot. The CPU is an Intel Core i5-12450HX and the GPU is an NVIDIA RTX 2050 with 4 GiB of VRAM. See the [Phase 0 report](PHASE_0_REPORT.md) for the installation and hardware inventory.

## Implementation

| Path | Responsibility |
| --- | --- |
| `backend/core/config.py`, `backend/core/device.py` | Validated configuration, environment and CLI precedence, CPU and CUDA selection |
| `backend/models/grounding_dino/__init__.py` | Pinned snapshot lookup and Safetensors loading |
| `backend/models/grounding_dino/detector.py` | One model per detector session, synchronized timings and memory peaks, model errors |
| `backend/models/grounding_dino/postprocessing.py` | Original-pixel clipping, ranked results, optional same-phrase NMS |
| `backend/services/query_processor.py`, `backend/services/detection_service.py` | Phrase normalization and association, image detection, counts and result schema |
| `backend/utils/image_utils.py`, `visualization.py`, `result_exporter.py` | Image decoding and orientation, OpenCV rendering and preview, per-search exports |
| `scripts/detect_image.py`, `scripts/benchmark_detector.py` | Single and interactive image searches, repeatable performance measurements |
| `tests/test_config.py`, `test_query_processor.py`, `test_image_utils.py`, `test_detection_engine.py`, `test_result_exporter.py` | Unit and real-model integration tests |
| `.env.example`, `README.md` | Settings and usage |

The engine uses batch size one and reuses the loaded processor and model across queries. The box and text threshold defaults are 0.40 and 0.30. Prompt association is set only when the returned label matches one requested phrase after article and whitespace normalization. The result includes an EXIF-oriented reference size for every box. JSON counts model detections after filtering and has no fabricated rows for empty results.

The [installed Transformers API](https://huggingface.co/docs/transformers/v4.57.1/model_doc/grounding-dino) provides phrase-aware postprocessing. Loading from a pinned local snapshot avoids network probes for optional processor configuration in this version. PyTorch reports CUDA memory peaks per inference without clearing its allocator cache between calls.

## Benchmark protocol

The benchmark used the 640 × 480 COCO photo from the Phase 0 cache with the query `Find a cat and a remote control`, score thresholds 0.40 and 0.30, FP32, and NMS disabled. Each device process started once, reused its model across both sizes, and took two warm-up passes per size after the first image. The first-size record includes the first forward pass on that device. The larger size record is its first pass after testing the smaller size. P95 uses nearest rank and is the highest measured value for these sample counts.

Benchmark preprocessing includes processor resize, tensor preparation, and transfer. Timings and CUDA peak stats cover the detector call and exclude image decode, visualization, JSON export, and model loading. The application result additionally includes image decoding in preprocessing. CUDA reserved memory includes previously retained blocks in the same process.

### FP32 measurements

Cached model load took **23.07 s on CUDA** and **6.41 s on CPU**. Each resolution used 10 measured CUDA runs and 5 measured CPU runs after warm-up. All times are milliseconds.

| Device | Short × long target | Actual tensor NCHW | First forward | First total | Warm forward mean / median / P95 | Warm total mean / median / P95 |
| --- | --- | --- | ---: | ---: | --- | --- |
| RTX 2050 | 640 × 1024 | 1 × 3 × 640 × 853 | 3,444.36 | 3,572.30 | 557.31 / 561.41 / 565.73 | 681.14 / 679.56 / 708.71 |
| RTX 2050 | 800 × 1333 | 1 × 3 × 800 × 1066 | 800.94 | 972.93 | 716.64 / 715.04 / 771.73 | 836.95 / 808.70 / 1,011.72 |
| Core i5-12450HX | 640 × 1024 | 1 × 3 × 640 × 853 | 4,967.65 | 5,000.55 | 3,835.63 / 3,807.00 / 4,004.95 | 3,868.64 / 3,836.97 / 4,040.19 |
| Core i5-12450HX | 800 × 1333 | 1 × 3 × 800 × 1066 | 6,080.20 | 6,135.43 | 9,273.87 / 6,710.77 / 17,771.43 | 9,356.29 / 6,757.24 / 17,896.54 |

| Device and target | Warm preprocessing mean | Warm postprocessing mean | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: | ---: |
| CUDA 640 × 1024 | 116.72 ms | 7.11 ms | 1,366.90 MiB | 1,470.00 MiB |
| CUDA 800 × 1333 | 116.08 ms | 4.23 ms | 1,759.04 MiB | 2,032.00 MiB |
| CPU 640 × 1024 | 32.19 ms | 0.82 ms | — | — |
| CPU 800 × 1333 | 81.12 ms | 1.30 ms | — | — |

All sizes and devices produced two cats and one remote control. Every repeated run matched all three boxes from the first pass at its size, with zero matching-score change at the recorded precision. On CUDA, matching the two sizes by label and box IoU gave mean box IoU **0.9944** and maximum absolute score change **0.0377**. On CPU the corresponding values were **0.9943** and **0.0370**. `outputs/phase1_benchmark_cuda.json` · `outputs/phase1_benchmark_cpu.json`

For the RTX 2050, use **FP32, batch size one, 640 × 1024, thresholds 0.40 / 0.30**, and leave NMS off unless duplicates need filtering. The smaller size reduced median total time by about 16% and peak allocated GPU memory by about 22% on this fixture. The CLI retains the 800 × 1333 Phase 0 resize settings by default. Set `--short-edge 640 --long-edge 1024` to use the measured recommendation.

### Precision check

The separate CUDA precision experiment reused one model at 640 × 1024 for a five-pass comparison. FP32 and FP16 autocast both detected the same three objects on the original COCO image and on its mirrored derivative.

| Precision | Median forward | Peak allocated |
| --- | ---: | ---: |
| FP32 | 439.44 ms | 1,366.84 MiB |
| CUDA FP16 autocast | 336.59 ms | 1,647.44 MiB |

Mean IoU versus FP32 was 0.9996 on the original and 0.9992 on the mirrored photo. The largest score difference was 0.0060. FP32 remains the default. The opt-in `--precision amp-fp16` setting requires a CUDA GPU with compute capability 7.0 or newer. The experiment covers one scene and a geometric derivative. `outputs/phase1_precision_experiment.json`

The implemented autocast option also passed the standard benchmark with 10 measured CUDA runs at 640 × 1024. Warm total latency was 384.50 ms mean, 383.62 ms median, and 399.19 ms P95. Peak allocated and reserved VRAM were 1,626.26 and 1,734.00 MiB. `outputs/phase1_benchmark_cuda_amp.json`

## Validation and example exports

- All 18 tests passed offline, including real CPU and CUDA detection, CUDA autocast, same-instance reuse, an empty result on a blank scene, and a mirrored WEBP derivative of the cached photo. `outputs/phase1_tests.log`
- The original Phase 0 smoke test passed on CUDA in the suite and on CPU in a separate run. `pip check` and Python compilation passed. `outputs/phase1_smoke_cpu.log`
- The offline CLI produced three detections and saved both files. The scores were 51.4% for the remote control and 46.4% and 44.4% for the two cats. `outputs/Phase 1 CLI examples/detection-gmsl52bo/annotated.png` · `outputs/Phase 1 CLI examples/detection-gmsl52bo/result.json`
- Two interactive queries generated separate output folders with one model-loading event. The negative query `Find a giraffe.` on the COCO photo produced a false positive on a cat at a 0.4498 matching score. The engine preserves the actual model output. The distinct blank-scene test verified the empty path. `outputs/phase1_interactive.log`
- OpenCV reported the WIN32 HighGUI backend. Annotation rendering was visually checked. The desktop preview window was left unopened.

## Limitations

The quality comparison measures agreement on this image. It provides no general accuracy estimate, small-object recall estimate, or video throughput estimate. The query parser accepts short English descriptions and conjunctions. Grounding DINO can miss objects or produce false matches. Spatial relationships and attribute verification were outside the benchmark and implementation.

The Phase 1 image engine is ready for review. Phase 2 awaits approval.
