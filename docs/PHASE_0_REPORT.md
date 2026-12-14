# VisionSearch AI Phase 0 report

Paths under `outputs/` refer to locally generated artifacts excluded from the public repository.

Host inspection date is 14 December 2026.

## Host

| Item | Observed |
| --- | --- |
| OS | Windows 11 Home Single Language 26H2, x64, build 26300.10253 |
| CPU | Intel Core i5-12450HX, 8 cores and 12 logical processors |
| RAM | 12 GiB installed, 11.71 GiB visible to Windows |
| Discrete GPU | NVIDIA GeForce RTX 2050, compute capability 8.6 |
| Discrete VRAM | 4,096 MiB total, with 3,955 MiB free at the initial targeted query |
| Integrated GPU | Intel UHD Graphics |
| NVIDIA driver | 610.88, WDDM, with a driver-advertised CUDA capability of 13.3 |
| CUDA toolkit | `nvcc` was absent from PATH. The official PyTorch binary bundles the CUDA 12.6 runtime. |
| Python installations | 3.10.11, 3.12.10, and 3.13.5. The PATH interpreter was 3.12.10. |
| Git | 2.55.0.windows.5 |
| Disk | 82.33 GiB free on C: before setup |
| Initial workspace | Empty directory with no Git repository |

## Version selection

Python 3.12.10 x64 was already installed and has a matching Windows wheel for the chosen PyTorch build. Phase 0 uses PyTorch 2.8.0 and Torchvision 0.23.0 from the official wheel index. The CUDA 12.6 build targets the available NVIDIA GPU. The script also supports the corresponding CPU wheels, and the smoke test can force CPU on the CUDA installation. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/) · [CUDA 12.6 wheel index](https://download.pytorch.org/whl/cu126/torch/) · [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)

Grounding DINO uses the native Hugging Face Transformers implementation with its PyTorch attention path. The workspace uses the pinned publisher revision `a2bb814dd30d776dcf7e30523b00659f4f141c71` and the Safetensors checkpoint. [Architecture reference](https://github.com/IDEA-Research/GroundingDINO) · [Official checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)

## Local validation

The isolated `.venv` uses Python 3.12.10. `pip check` found no broken requirements. PyTorch, Torchvision, OpenCV, NumPy, Pillow, Transformers, and Safetensors imported successfully. An OpenCV color conversion and Torchvision non-maximum suppression on CPU and CUDA passed. PyTorch reported CUDA available with runtime 12.6 and detected the RTX 2050 as `cuda:0`. It reported 4,095 MiB of device memory after truncation to whole MiB. Setup also passed on a rerun using the installed packages and final pins. `outputs/setup_rerun.log`

The pinned 689,359,096-byte Safetensors checkpoint was cached under `checkpoints/huggingface`. Its SHA-256 matched the Hub cache digest, `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`.

### Grounding DINO smoke test

Both tests passed offline with the same 640 × 480 COCO photo and the prompts `a cat` and `a remote control`. The box score threshold was 0.40 and the text threshold was 0.30. [Transformers reference example](https://huggingface.co/docs/transformers/v4.57.1/model_doc/grounding-dino) · [Pinned photo](https://huggingface.co/datasets/huggingface/documentation-images/blob/6c9281a0d8895d8236d4f47ea85cedade950b29e/coco_sample.png)

| Device | Cached model load | Forward pass | Preprocessing through returned detections | Result |
| --- | ---: | ---: | ---: | --- |
| NVIDIA RTX 2050, `cuda:0` | 19,037.60 ms | 3,026.88 ms | 3,191.34 ms | Pass, 3 detections |
| Intel Core i5-12450HX, CPU (8 PyTorch threads) | 15,158.16 ms | 14,835.79 ms | 14,890.32 ms | Pass, 3 detections |

Each latency comes from the first image in a fresh Python process. CUDA timings include device synchronization. The end-to-end inference interval starts at preprocessing and excludes file loading and model initialization. Sustained video throughput was outside this test.

| Label | CUDA score | CUDA box (x₁, y₁, x₂, y₂) | CPU score | CPU box (x₁, y₁, x₂, y₂) |
| --- | ---: | --- | ---: | --- |
| a cat | 0.47849 | (344.69, 23.11, 637.18, 374.27) | 0.47854 | (344.70, 23.11, 637.18, 374.27) |
| a cat | 0.43813 | (12.27, 51.91, 316.86, 472.44) | 0.43790 | (12.27, 51.91, 316.86, 472.43) |
| a remote control | 0.47594 | (38.58, 70.01, 176.78, 118.18) | 0.47609 | (38.59, 70.01, 176.78, 118.18) |

Raw results are in `outputs/grounding_dino_auto.log` and `outputs/grounding_dino_cpu.log`.

## Installed packages

| Purpose | Packages |
| --- | --- |
| PyTorch runtime | torch 2.8.0+cu126, torchvision 0.23.0+cu126 |
| Image processing | NumPy 2.2.6, OpenCV 4.12.0.88, Pillow 12.1.1 |
| Model and cache | Transformers 4.57.1, huggingface-hub 0.36.0, Safetensors 0.6.2 |
| Packaging | pip 25.3, setuptools 80.9.0, wheel 0.45.1 |
| Transitive dependencies | certifi 2026.11.20, charset-normalizer 3.5.3, colorama 0.4.6, filelock 4.2.4, fsspec 2026.9.0, idna 3.22, Jinja2 3.1.6, MarkupSafe 3.0.3, mpmath 1.3.0, networkx 3.7, packaging 26.4, PyYAML 6.0.4, regex 2026.12.10, requests 2.34.2, sympy 1.14.0, tokenizers 0.22.2, tqdm 4.70.1, typing-extensions 4.16.0, urllib3 2.8.0 |

## Limitations and readiness

The shell sandbox initially blocked CIM queries and package-host DNS resolution. Read-only hardware inspection and the required external downloads succeeded with approval. Both smoke tests then ran in the workspace sandbox with Hugging Face offline mode enabled.

The CPU inference fallback was verified using the CUDA-enabled wheels. Installing the separate CPU-only wheels remains untested. Phase 0 is ready for Phase 1 approval. The project layout and activation commands are in the [README](../README.md).
