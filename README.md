# VisionSearch AI
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8)
![License](https://img.shields.io/badge/License-MIT-green)
![Version](https://img.shields.io/badge/Version-0.2.1-blue)
![Tests](https://img.shields.io/badge/Tests-34%20passed-brightgreen)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4)

**Describe it. Find it. Track it.**

VisionSearch AI is a local computer-vision tool that finds objects in images and webcam feeds from short text queries. Open-vocabulary detection helps when a fixed list of object classes cannot express what you want to find. The live preview updates independently of inference and can use optical flow to reduce box lag between AI results.

**Version v0.2.1 · Phase 2.1 Completed · Windows x64**

## Features and status

- Text-guided detection for local JPG, JPEG, PNG, and WebP images, with an interactive query mode.
- Live OpenCV webcam preview with independent capture and inference workers and bounded latest-frame buffering.
- Optional phrase-scoped scoring, conservative synonyms, same-category duplicate filtering, CPU optical-flow tracking, and temporal confirmation.
- Optional local CLIP crop verification for research experiments.
- Annotated PNGs, JSON results, synchronized webcam screenshots, and session metrics.
- CPU inference, CUDA acceleration, optional FP16 autocast, and offline use after setup.

This release covers Phases 0 through 2.1. The [changelog](CHANGELOG.md) and phase reports describe completed milestones. The roadmap below lists future work.

## Stack and architecture

Python 3.12, PyTorch and Torchvision, Hugging Face Transformers and Hub, Grounding DINO Tiny, OpenCV, NumPy, and Pillow. The optional verifier uses OpenAI CLIP ViT-B/32 through Transformers.

```mermaid
flowchart LR
    Q["Text query"] --> D["Grounding DINO Tiny"]
    I["Local image"] --> D
    C["OpenCV webcam capture"] --> B["Latest-frame buffer"]
    B --> D
    D --> P["Phrase scoring and filtering"]
    P --> V["Optional CLIP verification"]
    V --> T["Optional optical flow and temporal confirmation"]
    B --> R["Independent preview"]
    T --> R
    T --> O["Annotated PNG and JSON"]
```

```text
backend/      Configuration, model adapters, detection, tracking, and rendering
scripts/      Windows setup, checkpoint preparation, CLIs, and benchmarks
tests/        Unit tests and cached-model integration tests
test_images/  Public evaluation manifest with source and attribution metadata
docs/         Phase reports and third-party notices
checkpoints/  Local model and smoke-test cache
outputs/      Local exports, validation logs, and benchmark artifacts
```

## Requirements

- Windows x64 and Python 3.12 x64. Windows 11 and Python 3.12.10 were validated.
- A webcam and Windows desktop camera permission for live mode.
- An NVIDIA GPU with a compatible driver for the CUDA 12.6 wheel, or a CPU-only installation. The validated laptop has an Intel Core i5-12450HX, 12 GiB RAM, and an RTX 2050 with 4 GiB VRAM.
- Internet access for initial setup. Allow several GB for the CUDA environment and about 690 MB for Grounding DINO. Optional CLIP adds about 605 MB.

## Install and prepare checkpoints

From the repository root in PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
.\.venv\Scripts\python.exe -m scripts.download_models
```

Setup uses the installed Python 3.12 interpreter and selects the compatible PyTorch wheel. Pass `-Device Cpu` for a CPU-only environment, `-Device Cuda` to require CUDA, or `-PythonExecutable` with the path to a specific Python 3.12 x64 interpreter. See [requirements.txt](requirements.txt) for the package pins.

The downloader prepares the pinned Grounding DINO Tiny Safetensors snapshot and the public smoke-test image in `checkpoints/huggingface`. The repositories are public and the downloader uses unauthenticated access. Use `--clip` to also download the pinned CLIP ViT-B/32 research checkpoint, and `--check-only` to verify the cache offline. Keep `HF_HUB_OFFLINE` and `VISIONSEARCH_OFFLINE` unset during initial downloads. Runtime `--offline` uses locally cached assets. See [the configuration template](.env.example) for optional environment overrides.

For the commands below, activate the environment with `. .\.venv\Scripts\Activate.ps1`, or use `.\.venv\Scripts\python.exe` in place of `python`.

## Detect objects in an image

```powershell
python -m scripts.detect_image --image "test_images/my photo.jpg" --query "Find a laptop and a mobile phone" --device auto --offline
```

Replace the example path with your own image. Use `--interactive` in place of `--query` to reuse the loaded model across searches. Use `--preview` for a local OpenCV window. Each search writes `annotated.png` and `result.json` under a unique directory in `outputs/`.

## Live webcam detection

In VS Code, open the repository folder, choose `.venv\Scripts\python.exe` as the interpreter, and launch the following from its PowerShell terminal:

```powershell
python -m scripts.detect_webcam --camera 0 --query "Find a mobile phone and a laptop" --device auto --preset balanced --offline
```

Choose `--camera 1` or another index for an external camera. On Windows, automatic backend selection tries DirectShow and then Media Foundation. Use `--backend msmf` or `--backend dshow` to select one explicitly. If the camera is busy or inaccessible, check Windows desktop-app camera access and close other applications using it. The camera negotiates the actual format after the app requests 1280 × 720 at 30 FPS.

With the preview window focused:

| Key | Action |
| --- | --- |
| **N**, then **Enter** | Enter and apply a new query. **Esc** cancels editing. |
| **Space** | Pause or resume preview and inference. |
| **[** / **]** | Lower or raise the box threshold by 0.05. |
| **-** / **=** | Lower or raise the text threshold by 0.05. |
| **R** | Clear the active query and boxes. |
| **S** | Save a synchronized screenshot and JSON. Without fresh detections, save the frame with an empty detection list. |
| **Q**, **Esc**, or close the window | End the session and write its report. |

### Phase 2.1 accuracy and fast tracking

```powershell
python -m scripts.detect_webcam --camera 0 --query "Find a mobile phone and a water bottle" --device cuda --preset fast --precision amp-fp16 --min-interval 0.10 --box-threshold 0.40 --text-threshold 0.40 --phrase-scoring --synonyms --nms-iou 0.50 --tracking --confirm-updates 2 --offline
```

This profile uses a 480 × 800 resize target. Move the phone and bottle, briefly occlude either object, then change the query while inference runs. The overlay distinguishes AI detections, optical-flow updates, tentative boxes, and verification status. In a tracked export, compare `capture_sequence` and `detection_frame_sequence` for frame alignment. The original AI frame is recorded separately.

Use `--preset balanced --precision fp32` for the 640 × 1024 option. On CPU, omit tracking if inference takes longer than the bounded frame history. `--clip-device cuda` or `--clip-device cpu` enables experimental verification after the optional checkpoint is cached.

## Verified benchmarks

Measured on the RTX 2050 laptop. The physical camera measurement and the controlled replay measurements used different inputs.

| Test | Measured result |
| --- | --- |
| Phase 1 static image, 640 × 1024 FP32 | 680 ms warmed median processing on CUDA. 3.84 s on CPU. |
| Phase 2 physical webcam, 1280 × 720 | 30.46 capture FPS alone. 25.13 capture FPS and 1.50 inference FPS with CUDA. |
| Phase 2.1 native replay, baseline to tuned tracking profile | 1.37 to 2.00 AI FPS. Display changed from 25.70 to 22.46 FPS. |
| Phase 2.1 controlled motion | Median box-center error fell from 64.8 px to 1.8 px over 16 frames. |
| Phase 2.1 labeled evaluation, baseline to tuned profile | True positives stayed at 15, false positives fell from 3 to 0, and misses stayed at 3 across 17 cases. |

These are local measurements from a small evaluation set. See the [Phase 0](docs/PHASE_0_REPORT.md), [Phase 1](docs/PHASE_1_REPORT.md), [Phase 2](docs/PHASE_2_REPORT.md), and [Phase 2.1](docs/PHASE_2_1_REPORT.md) reports for methodology, latency, memory, and accuracy trade-offs.

## Tests and limitations

After preparing the checkpoint cache:

```powershell
$env:HF_HUB_OFFLINE = '1'
python -m unittest discover -v
Remove-Item Env:HF_HUB_OFFLINE
```

CUDA-specific tests require CUDA. The optional CLIP integration test requires the cached CLIP weights. The offline suite uses a public fixture and can run without a webcam.

Grounding DINO can misidentify objects, miss small objects, or respond differently to similar queries. Matching scores and CLIP similarities are uncalibrated. Optical flow can drift or lose objects under blur, occlusion, or large viewpoint changes. Camera and display FPS measure different stages. The benchmark results do not generalize to other scenes or devices. Local images, recordings, and generated outputs are excluded from Git.

## Roadmap

- **Completed:** environment and checkpoint setup, static detection, asynchronous webcam inference, and Phase 2.1 accuracy and tracking experiments.
- **Planned, pending approval:** SAM 2 segmentation and mask tracking, followed by broader real-world evaluation. The current tracking implementation uses OpenCV optical flow.

## Acknowledgements and license

VisionSearch uses Grounding DINO Tiny by IDEA-Research and optionally OpenAI CLIP ViT-B/32. Evaluation photos and annotation sources are credited in the [evaluation manifest](test_images/phase2_1_manifest.json). See [third-party notices](docs/THIRD_PARTY_NOTICES.md) for model, dataset, and dependency terms.

VisionSearch AI source code is licensed under the [MIT License](LICENSE).

Third-party models, datasets, and dependencies remain subject
to their respective licenses and attribution requirements.
See [Third-Party Notices](docs/THIRD_PARTY_NOTICES.md)
for further details.
