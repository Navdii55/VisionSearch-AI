# VisionSearch AI Phase 3 report

## Compatibility and baseline

The audit started with a clean `phase-3-sam2` branch, version `0.2.1`, and a passing baseline of 34 offline tests. The Windows 11 x64 environment had Python 3.12.10, PyTorch 2.8.0+cu126, Torchvision 0.23.0+cu126, and Transformers 4.57.1. NVIDIA reported 4,096 MiB total and 3,955 MiB free on the RTX 2050 at the start of the audit.

No packages or toolchains were installed. The installed Transformers image and video predictors use Meta’s pinned SAM 2.1 Hiera Tiny Safetensors conversion from the local cache. This avoids the optional native SAM 2 CUDA build. The image loader validated its required parameter keys against the checkpoint. [Pinned Tiny checkpoint](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) · [Transformers 4.57.1 video predictor](https://github.com/huggingface/transformers/blob/v4.57.1/docs/source/en/model_doc/sam2_video.md)

## Architecture and validation

- Static segmentation adds one prompt per accepted DINO box, including separate boxes for the same semantic label. The JSON associates the original detector score and box with a binary PNG, mask box, pixel area and, when supplied by SAM, mask quality.
- The webcam capture and preview threads keep their Phase 2 scheduling. One inference worker handles optional CLIP, DINO re-detection and SAM. A bounded session tracks the latest sampled frames in memory. Its CPU memory state and one-entry vision cache are reset at the configured frame limit or when the query generation, image dimensions, or visibility require reseeding. Camera frames are saved only through an explicit screenshot command.
- The identity service uses semantic compatibility, mask and box overlap, motion checks, and an ambiguity margin. Lost masks disappear. A fresh detector result can restore a recent ID given sufficient spatial evidence. Otherwise it starts a new ID. IDs do not reset their ordinal during a process.
- The preview inset is labeled with its SAM source frame. The newest camera frame remains independent. Mask screenshots export the exact stored frame and retain the DINO anchor sequence where known. The existing detection-only and OpenCV optical-flow paths are still available.

## Static and controlled video results

The cached COCO cats photo produced three static masks for two cats and a remote control. At 640 × 480, the corresponding mask areas were 57,192, 49,211 and 4,174 pixels. SAM’s mask quality estimates were 0.982, 0.976 and 0.973. The three DINO scores were approximately 0.478, 0.438 and 0.476. These are model outputs. The experiment had no independent ground-truth masks for computing mask IoU. Local export `outputs/phase3_static/detection-m36mbsad/`.

The video predictor was run on a controlled translation of the same photo, seeded with one and then two box prompts. The one-object run produced nonempty masks on all six frames. The two-object run produced two nonempty masks across 12 frames, with its predictor state reseeded at frame 7. Successive frames ran through genuine SAM 2 video propagation. Output masks were aligned to each processed image. Local measurements `outputs/phase3_video_one.json` and `outputs/phase3_video_two.json`.

| SAM test | Warm median | Warm P95 | Peak CUDA allocated / reserved |
| --- | ---: | ---: | ---: |
| Standalone CPU image, two prompts | 4,055 ms | 4,340 ms | — |
| Standalone CUDA FP32 image, two prompts | 258 ms | 267 ms | 498 / 812 MiB |
| CUDA DINO and CUDA SAM FP32 image | 261 ms | 268 ms | 1,160 / 1,566 MiB |
| CUDA DINO and CPU SAM FP32 image | 3,986 ms | 4,217 ms | 1,367 / 1,470 MiB |
| CUDA DINO and offloaded CUDA SAM FP32 image | 352 ms | 377 ms | 1,160 / 1,566 MiB |
| CUDA DINO and CUDA SAM FP16-autocast image | 169 ms | 182 ms | 1,098 / 1,486 MiB |
| Standalone CUDA video, one object | 457 ms | 549 ms | 544 / 854 MiB |
| Standalone CUDA video, two objects | 684 ms | 880 ms | 544 / 856 MiB |
| Standalone CUDA FP16-autocast video, two objects | 274 ms | 301 ms | 487 / 686 MiB |

The image rows measure SAM only after the first call. Combined configurations keep DINO resident while timing SAM, or move SAM to CPU between calls in the offload variant. The DINO time and first combined call are recorded separately in each profile JSON. In the hybrid row, peak CUDA memory comes from DINO. Windows peak working set ranged from approximately 1.22 GiB for standalone CUDA image inference to roughly 3 GiB in the hybrid run. Optional CLIP was disabled in combined benchmarks. Image autocast kept the same two binary mask areas as FP32. The four-frame video autocast run produced two nonempty masks on every frame, with areas within a few pixels of the matching FP32 frames. The live default stays FP32 because the short autocast runs do not establish wider video quality. Local follow-ups `outputs/phase3_hybrid_final.json` and `outputs/phase3_video_amp.json`.

## Asynchronous replay and reacquisition

On the same controlled 640 × 480, 24 FPS encoded replay, the headless pipeline captured **21.31 FPS** in both modes over 16 measured seconds. The optical-flow baseline completed **1.94 DINO calls/s** and **21.00 flow updates/s**. With SAM, the pipeline completed **0.38 DINO calls/s**, **1.56 mask updates/s**, and **1.19 temporal propagations/s**. Median/P95 SAM update latency was **517/680 ms** and mask publication age was **625/875 ms**. The process peaked at approximately **1.92 GiB** working set with SAM. Both worker modes shut down cleanly. This short comparison crossed multiple predictor resets. It does not establish long-duration memory stability. Local details `outputs/phase3_replay/replay.json`.

The controlled loss run included partial occlusion, a 100-pixel translation, a fully occluded frame, an exit frame and re-entry. The first partial-occlusion update produced two replacement IDs. The fast-motion step kept those two IDs. Full occlusion and exit both produced zero visible masks. At re-entry, the cat regained its recent ID in about **1.03 s** from submission of that replay step, and the remote control received a new ID. The run logged two loss transitions, one reacquisition and three expirations. The separate two-cat propagation test and same-category identity tests cover multiple objects without claiming uninterrupted IDs. Local trace `outputs/phase3_replay/loss.json`.

The native OpenCV preview replay measured **21.38 capture FPS** for both profiles. Display FPS was **20.63** for optical flow and **21.25** for SAM over the measured eight seconds. The SAM run delivered **1.50 mask updates/s**, including **1.13 propagations/s**, at a median mask age of **672 ms**. It peaked at approximately **1,591 MiB allocated** and **1,778 MiB reserved** on CUDA. The actual screenshot recorded capture frame 244 with both binary masks exported from frame 244. Both worker pairs shut down. Local replay results `outputs/phase3_native/replay.json`. The fixture was replayed through the webcam architecture. No physical webcam was accessed in Phase 3.

## Configuration for manual review

Start with the lightweight profile, CUDA FP32, and two active masks. The asynchronous benchmark used a four-frame predictor cap and a 0.30 s minimum mask interval. At the measured speed, inference often takes longer than that interval. CPU is a fallback for memory-constrained systems and is slower. Optical-flow mode remains the faster live option when you need box updates without masks.

From the project root in VS Code PowerShell:

```powershell
. .\.venv\Scripts\Activate.ps1
python -m scripts.download_models --sam2 --check-only
python -m scripts.detect_image --image "test_images/test.jpeg" --query "Find a mobile phone and a water bottle" --device cuda --segment --offline
python -m scripts.detect_webcam --camera 0 --query "Find a mobile phone and a water bottle" --device cuda --preset balanced --segment --tracking --mask-interval 0.30 --offline
```

The static command uses a local image supplied by the operator. During a live manual test, use **M** for SAM, **T** for temporal propagation, **V** for the mask view, **X** to reset associations, **,** and **.** for opacity, and **S** for a synchronized export. Then change the prompt, introduce a brief occlusion and re-entry, and compare the exported capture and mask sequences. The official Tiny processor uses its checkpoint resolution. The application does not change that preprocessing size.

## Files

- Added `backend/models/sam2/config.py`, `predictor.py`, `backend/services/object_identity.py`, `mask_tracking.py`, and `segmentation.py`.
- Added `scripts/sam_arguments.py`, `benchmark_sam2.py`, `benchmark_phase3_live.py`, and `tests/test_sam2_phase3.py`.
- Extended the detector service, webcam session, visualization, result exporter, checkpoint downloader, image and webcam CLIs. Updated the README, changelog, third-party notices, and version.

## Readiness

The full offline suite passed **42 tests**, including all 34 baseline tests and real cached SAM image and two-object video inference. Nine targeted worker and SAM tests also passed after the final worker reset and fallback changes. The model downloader verified the pinned checkpoints in the existing cache. Local logs `outputs/phase3_baseline_tests.log`, `outputs/phase3_tests.log`, and `outputs/phase3_final_worker_tests.log`.

This report covers the Phase 3 replay and controlled re-entry experiments. The operator later completed physical webcam testing for v0.3.0. Wider mask ground truth and long-session stability remain open. See the [Phase 3.1 report](PHASE_3_1_REPORT.md) for the follow-up measurements.
