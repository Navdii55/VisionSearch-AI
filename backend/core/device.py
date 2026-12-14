def resolve_device(requested: str = "auto"):
    import torch

    if requested == "cpu":
        return torch.device("cpu")
    if requested in {"auto", "cuda"}:
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if requested == "auto":
            return torch.device("cpu")
        raise RuntimeError("CUDA was requested, but PyTorch reports no available CUDA device.")
    raise ValueError(f"Unsupported device {requested!r}. Use auto, cpu, or cuda.")
