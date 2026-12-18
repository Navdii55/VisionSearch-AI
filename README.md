# VisionSearch AI
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C)
![OpenCV](https://img.shields.io/badge/OpenCV-4.12-5C3EE8)
![License](https://img.shields.io/badge/License-MIT-green)
![Version](https://img.shields.io/badge/Version-0.4.0-blue)
![Tests](https://img.shields.io/badge/Tests-53%20passed-brightgreen)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D4)

**Describe it. Find it. Track it.**

VisionSearch AI is a local computer-vision tool that finds objects in images and webcam feeds from short text queries. Open-vocabulary detection helps when a fixed list of object classes cannot express what you want to find. The live preview updates independently of inference and can use optical flow to reduce box lag between AI results.

**v0.4.0 · Phase 4 · Windows x64**

## Features and status

- Text-guided detection for local JPG, JPEG, PNG, and WebP images, with an interactive query mode.
- Live OpenCV webcam preview with independent capture and inference workers and bounded latest-frame buffering.
- Optional phrase-scoped scoring, conservative synonyms, same-category duplicate filtering, CPU optical-flow tracking, and temporal confirmation.
- Optional local CLIP crop verification for research experiments.
- Optional SAM 2.1 Tiny instance masks for images and live video, with bounded temporal propagation and session-level object IDs.
- Frame-aligned live masks using optical flow, adaptive re-detection, and an optional delayed SAM inset.
- Intelligent search by colour, image-space relationship, apparent size, count, and exclusion.
- Annotated PNGs, JSON results, synchronized webcam screenshots, and session metrics.
- CPU inference, CUDA acceleration, optional FP16 autocast, and offline use after setup.

v0.4.0 adds intelligent search to images and live video. The operator successfully completed physical webcam testing, and all 53 offline tests passed. Release details are in the [changelog](CHANGELOG.md).

## Stack and architecture

Python 3.12, PyTorch and Torchvision, Hugging Face Transformers and Hub, Grounding DINO Tiny, OpenCV, NumPy, and Pillow. The optional verifier uses OpenAI CLIP ViT-B/32 through Transformers.

```mermaid
flowchart LR
    Q["Text query"] --> A["Rule-based query parser"]
    A --> D["Grounding DINO Tiny"]
    I["Local image"] --> D
    C["OpenCV webcam capture"] --> B["Latest-frame buffer"]
    B --> D
    D --> P["Phrase scoring and filtering"]
    P --> V["Optional CLIP verification"]
    V --> T["Optical flow or optional SAM 2.1 mask tracking"]
    B --> R["Independent preview"]
    T --> F["Colour evidence and geometry filters"]
    A --> F
    F --> R
    F --> O["Annotated PNG and JSON"]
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

## Live segmentation

Download the pinned optional Tiny checkpoint once. This uses the existing Windows environment and stores the roughly 156 MB Safetensors weights under the ignored cache.

```powershell
python -m scripts.download_models --sam2
python -m scripts.download_models --sam2 --check-only
python -m scripts.detect_image --image "test_images/test.jpeg" --query "Find a mobile phone and a water bottle" --device cuda --segment --offline
python -m scripts.detect_webcam --camera 0 --query "Find a mobile phone and a water bottle" --device cuda --preset balanced --segment --tracking --offline
```

Supply a local image path for the static command. Live segmentation projects fresh SAM masks onto the latest camera frame with optical flow. Masks disappear when flow fails or SAM evidence expires. Use `--mask-inset` to see the original SAM output on its source frame. Screenshots export the frame that matches the masks, per-instance binary PNGs, a combined mask visualization, and JSON with the SAM source sequence and whether flow was used.

| Live key | Segmentation action |
| --- | --- |
| **M** | Toggle segmentation. |
| **V** | Cycle boxes, masks, both, contours, and original. |
| **I** | Toggle the delayed inset. |
| **T** | Toggle temporal SAM 2 tracking. With temporal tracking off, masks are independently seeded. |
| **X** | Reset active tracking and object associations. |
| **,** / **.** | Adjust mask opacity. |
| **S** | Save frame-aligned results. The Phase 2 controls remain available. |

For the RTX 2050, start with the default `lightweight` profile for two objects. Try `--segment-profile balanced` for three objects. CUDA webcam sessions launched with `--segment` default to FP16 autocast for both models. `--precision fp32 --sam-precision fp32` selects FP32 for comparison. The inference worker warms both models while capture and preview continue. Override the mask limits with `--max-objects`, `--mask-history`, `--mask-interval`, `--redetect-interval`, and `--mask-stale`. Use `--sam-device cpu` or `--sam-offload` when CUDA memory is limited. If SAM 2 fails to load or runs out of memory, live mode falls back to detection and reports the error.

To run controlled video propagation or an asynchronous replay without opening a physical camera:

```powershell
$fixture = (Get-ChildItem checkpoints -Recurse -Filter coco_sample.png | Select-Object -First 1).FullName
python -m scripts.benchmark_sam2 --image $fixture --video --objects 2 --frames 12 --output outputs/phase3_video_two.json
python -m scripts.benchmark_phase3_live --image $fixture --output-dir outputs/phase3_1_replay_2 --objects 2 --seconds 8
python -m scripts.benchmark_phase3_live --image $fixture --output-dir outputs/phase3_replay --loss
```

SAM propagation is bounded by the active object and frame limits. Reacquisition can assign a new ID after an object leaves the scene. See the [Phase 3.1 report](docs/PHASE_3_1_REPORT.md) for paired precision and replay results, and the [Phase 3 report](docs/PHASE_3_REPORT.md) for the original implementation.

## Intelligent search

```powershell
$fixture = (Get-ChildItem checkpoints -Recurse -Filter coco_sample.png | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe -m scripts.detect_image --image $fixture --query "Find the largest cat" --device cuda --segment --offline
.\.venv\Scripts\python.exe -m scripts.detect_webcam --camera 0 --query "Find the black phone beside the white laptop" --device cuda --preset balanced --segment --segment-profile balanced --tracking --offline
```

Other queries include “How many blue bottles are visible?”, “Find all bottles except the red one”, and “Find the bottle between two laptops”. Match overlays are green and reference overlays are blue. The JSON result lists the matching count, detector scores, colour estimates, apparent pixel areas, condition outcomes, and uncertainty. Webcam exports record the colour source sequence separately from the tracked geometry sequence.

Colour comes from SAM foreground pixels when available, with a conservative central-box estimate otherwise. Relative size and spatial relationships use the image plane. Missing or ambiguous references suppress the relationship match. The preview and JSON report unsupported conditions. See the [Phase 4 report](docs/PHASE_4_REPORT.md) for the supported grammar, measurements, and manual tests.

## Verified benchmarks

Measured on the RTX 2050 laptop. The physical camera measurement and the controlled replay measurements used different inputs.

| Test | Measured result |
| --- | --- |
| Phase 1 static image, 640 × 1024 FP32 | 680 ms warmed median processing on CUDA. 3.84 s on CPU. |
| Phase 2 physical webcam, 1280 × 720 | 30.46 capture FPS alone. 25.13 capture FPS and 1.50 inference FPS with CUDA. |
| Phase 2.1 native replay, baseline to tuned tracking profile | 1.37 to 2.00 AI FPS. Display changed from 25.70 to 22.46 FPS. |
| Phase 2.1 controlled motion | Median box-center error fell from 64.8 px to 1.8 px over 16 frames. |
| Phase 2.1 labeled evaluation, baseline to tuned profile | True positives stayed at 15, false positives fell from 3 to 0, and misses stayed at 3 across 17 cases. |
| Phase 3 native replay, phase-2 optical flow to CUDA SAM 2 | Both captured at 21.38 FPS. SAM measured 1.50 mask FPS and 672 ms median mask age. |
| Phase 3.1 SAM video FP32 to FP16 autocast | Median SAM call fell from 786 to 375 ms with two objects and from 1,189 to 529 ms with three. Minimum mask IoU against FP32 was 0.9895 on the controlled fixture. |
| Phase 3.1 headless CUDA replay, two and three objects | 20.84 and 20.42 flow updates/s. Fresh SAM updates ran at 1.87/s in both runs. Peak reserved CUDA memory was 2,126 MiB. |
| Phase 4 headless CUDA replay, three objects | Spatial searches rendered at 19.25–20.25 FPS, with 0.25 DINO and 2.00–2.13 SAM updates/s. Peak reserved memory was 2,126 MiB. |

These are local measurements from a small evaluation set. Phase 3 and 3.1 performance figures come from controlled replay and precision benchmarks. See the [Phase 3 report](docs/PHASE_3_REPORT.md) and [Phase 3.1 report](docs/PHASE_3_1_REPORT.md) for methodology, latency, memory, and accuracy limits.

## Tests and limitations

After preparing the checkpoint cache:

```powershell
$env:HF_HUB_OFFLINE = '1'
python -m unittest discover -v
Remove-Item Env:HF_HUB_OFFLINE
```

CUDA-specific tests require CUDA. The optional CLIP and SAM 2 integration tests require their cached weights. The offline suite uses a public fixture and can run without a webcam.

Grounding DINO can misidentify objects, miss small objects, or respond differently to similar queries. Matching scores and CLIP similarities are uncalibrated. Optical flow can drift or lose objects under blur, occlusion, or large viewpoint changes. Camera and display FPS measure different stages. The benchmark results do not generalize to other scenes or devices. Local images, recordings, and generated outputs are excluded from Git.

## Roadmap

- **Implemented:** Phases 0–2.1 detection and optical-flow tracking, Phase 3 opt-in SAM 2.1 segmentation, and Phase 3.1 frame-aligned live masks with CUDA autocast and adaptive re-detection.
- **Phase 4:** rule-based filters, colour estimates, apparent size comparisons, and explainable image-space search.
- **Further validation:** long-session stability and segmentation accuracy on a broader set of labeled scenes, including fast motion and heavy occlusion.

## Acknowledgements and license

VisionSearch uses Grounding DINO Tiny by IDEA-Research and optionally OpenAI CLIP ViT-B/32. Evaluation photos and annotation sources are credited in the [evaluation manifest](test_images/phase2_1_manifest.json). See [third-party notices](docs/THIRD_PARTY_NOTICES.md) for model, dataset, and dependency terms.

VisionSearch AI source code is licensed under the [MIT License](LICENSE).

Third-party models, datasets, and dependencies remain subject
to their respective licenses and attribution requirements.
See [Third-Party Notices](docs/THIRD_PARTY_NOTICES.md)
for further details.
