# VisionSearch AI Phase 2 report

Paths under `outputs/` refer to locally generated artifacts excluded from the public repository.

Phase 2 adds local webcam search with the existing Phase 1 detector, the pinned Grounding DINO Tiny checkpoint, and the existing Python 3.12 environment. The balanced preset requests 1280 × 720 at 30 FPS. The default inference configuration uses FP32, batch size one, a 640 × 1024 resize target, thresholds 0.40/0.30, and at least 0.5 seconds between inference starts.

## Pipeline

| Path | Responsibility |
| --- | --- |
| `backend/utils/video_capture.py` | OpenCV capture by camera index, backend selection, negotiated metadata, paced replay for benchmarking |
| `backend/services/webcam_session.py` | Separate capture and inference workers, latest-frame publication, generation checks, staleness, telemetry, and shutdown |
| `backend/utils/webcam_overlay.py`, `visualization.py` | Preview HUD and shared detection box rendering |
| `backend/models/grounding_dino/detector.py` | Per-call thresholds with a shared model and processor |
| `scripts/detect_webcam.py` | Main-thread preview, keyboard controls, exact-frame screenshot export, and session report |
| `scripts/benchmark_webcam.py` | Separate capture and inference rates during headless camera and paced replay runs |
| `tests/test_webcam_session.py` | Async behavior, lifecycle, export behavior, and real local inference |

Capture, inference, and preview run independently. The session retains the latest captured frame and one latest detection result. Inference processes one frame at a time. A query, threshold, or pause-state change advances a generation counter, which immediately clears existing overlays and prevents work from an older generation from publishing a result. The freshness cutoff uses source-frame age including inference time. The preview can overlay recent detections on newer frames, and boxes can therefore lag moving subjects. A synchronized screenshot instead uses the exact inference frame and matching box metadata. [OpenCV VideoCapture reference](https://docs.opencv.org/4.12.0/d8/dfe/classcv_1_1VideoCapture.html)

## Physical camera measurements

Camera access was explicitly approved for index 0 and attempted without saving or uploading any frames. The restricted shell could not open index 0 through either DirectShow or Media Foundation. With sandbox approval, DirectShow opened index 0 and negotiated the requested 1280 × 720 at an advertised 30 FPS. Capture-only measurement processed 154 frames in 5.02 seconds at **30.46 FPS**. `outputs/phase2_camera_capture.json`

The FP32 CUDA pipeline measured **25.13 capture FPS** and **1.50 inference FPS** simultaneously in an eight-second headless run. Grounding DINO used a 1 × 3 × 576 × 1024 tensor. CUDA median forward latency was **539.43 ms**, median detector latency was **662.27 ms**, and P95 detector latency was **686.35 ms**. Peak CUDA allocation and reservation were **1,421 MiB** and **1,508 MiB**. Capture continued between inference completions. `outputs/phase2_camera_cuda.json`

## Controlled replay and precision comparison

The replay benchmark letterboxed the same cached COCO image into a 1280 × 720, 30 FPS MJPEG fixture. OpenCV decoded it at the encoded cadence as a controlled input for the same asynchronous workers. The benchmark processed 22 measured inferences in each 12-second CUDA run and 3 in the 16-second CPU run. All runs used a 1 × 3 × 576 × 1024 tensor and the balanced preset’s 0.5-second minimum inference interval.

| Configuration | Capture FPS | Inference FPS | Median forward | Median detector | P95 detector | Peak allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 2050 FP32 | 27.05 | 1.83 | 478 ms | 531 ms | 602 ms | 1,421 / 1,508 MiB |
| RTX 2050 FP16 autocast | 25.83 | 1.83 | 391 ms | 461 ms | 621 ms | 1,679 / 1,786 MiB |
| Core i5-12450HX FP32 | 26.94 | 0.19 | 4,342 ms | 4,388 ms | 4,397 ms | — |

FP16 autocast reduced median detector latency by 13% and increased peak allocated VRAM by 258 MiB in this run. With the 0.5-second minimum interval, measured throughput was essentially equal. FP32 remains the balanced default. The CPU path kept accepting replay frames during the slower inference. Its P95 describes only three completions. Detector latency covers model preprocessing, forward pass, and postprocessing. GPU memory figures come from the PyTorch allocator and exclude other processes. `outputs/phase2_replay_cuda_fp32.json` · `outputs/phase2_replay_cuda_amp.json` · `outputs/phase2_replay_cpu.json`

## Preview and validation

- All 24 offline tests passed, including the earlier Phase 0 and Phase 1 tests. Phase 0 smoke inference also passed in a separate forced-CPU run. `pip check` found no broken requirements. `outputs/phase2_tests.log` · `outputs/phase2_smoke_cpu.log`
- The async tests exercised capture during a blocked inference, latest-frame replacement, query generations, threshold changes, result expiry, pause/resume, reset, worker cleanup, and screenshots with and without a fresh inference result. The real-model async test found two cats and a remote control from the local cache.
- The native Windows OpenCV preview ran using a 640 × 480 cached replay fixture. At screenshot time it reported 26.4 display FPS and 26.6 capture FPS. The archive contains three detections and matching capture/inference sequence IDs of 144. Both workers shut down. `outputs/phase2_preview_validation/session.json` · `outputs/phase2_preview_validation/screenshots/detection-hzkyv28g/annotated.png` · `outputs/phase2_preview_validation/screenshots/detection-hzkyv28g/result.json`

## Scope and manual checks

The physical camera was measured headlessly. The window render and screenshot were tested on replay, and query/threshold/pause behavior was tested at the pipeline level. Use the [VS Code testing instructions](../README.md#live-webcam-search) to exercise the keyboard and preview together on your chosen physical camera. Camera numbering and negotiated modes depend on Windows and the driver. A driver call that fails to return can delay capture release. The session records any workers that remain after the bounded shutdown wait.

Phase 2 is ready for review. Phase 3 awaits approval.
