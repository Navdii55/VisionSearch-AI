import argparse
import importlib
from importlib.metadata import version
import json
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description="Verify VisionSearch Phase 0 dependencies.")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    modules = {
        "torch": "torch",
        "torchvision": "torchvision",
        "cv2": "opencv-python",
        "numpy": "numpy",
        "PIL": "Pillow",
        "transformers": "transformers",
        "safetensors": "safetensors",
    }
    for module in modules:
        importlib.import_module(module)

    import cv2
    import numpy as np
    import torch
    from torchvision.ops import nms

    gray = cv2.cvtColor(np.zeros((2, 2, 3), dtype=np.uint8), cv2.COLOR_BGR2GRAY)
    if gray.shape != (2, 2):
        raise RuntimeError("OpenCV color conversion returned an unexpected shape.")

    cuda_available = torch.cuda.is_available()
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "isolated_venv": sys.prefix != sys.base_prefix,
        "packages": {package: version(package) for package in modules.values()},
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": cuda_available,
        "cuda_devices": [],
    }
    for index in range(torch.cuda.device_count() if cuda_available else 0):
        properties = torch.cuda.get_device_properties(index)
        report["cuda_devices"].append({
            "index": index,
            "name": properties.name,
            "compute_capability": f"{properties.major}.{properties.minor}",
            "vram_mib": properties.total_memory // 1024**2,
        })

    print(json.dumps(report, indent=2), flush=True)
    devices = ["cpu", "cuda:0"] if cuda_available else ["cpu"]
    for device in devices:
        boxes = torch.tensor([[0., 0., 2., 2.]], device=device)
        scores = torch.tensor([0.9], device=device)
        if nms(boxes, scores, 0.5).tolist() != [0]:
            raise RuntimeError(f"Torchvision NMS returned an unexpected result on {device}.")
    if args.require_cuda and not cuda_available:
        raise SystemExit("CUDA is required. Verify the NVIDIA driver or rerun setup with -Device Cpu.")


if __name__ == "__main__":
    main()
