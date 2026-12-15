from backend.models.sam2.config import Sam2Settings
from backend.core.device import resolve_device
from backend.services.segmentation import VIEWS

PROFILES = {"lightweight": (2, 4, .45, 2.),
            "balanced": (3, 6, .30, 2.), "quality": (5, 8, .20, 1.5)}
SAM_ARGUMENTS = ("segment", "sam_device", "sam_precision", "segment_profile", "max_objects",
                 "mask_history", "mask_interval", "redetect_interval", "mask_stale", "sam_offload",
                 "mask_view", "mask_opacity")


def add_sam_arguments(parser):
    parser.add_argument("--segment", action="store_true")
    parser.add_argument("--sam-device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--sam-precision", choices=("fp32", "amp-fp16"))
    parser.add_argument("--segment-profile", default="lightweight", choices=PROFILES)
    parser.add_argument("--max-objects", type=int)
    parser.add_argument("--mask-history", type=int)
    parser.add_argument("--mask-interval", type=float)
    parser.add_argument("--redetect-interval", type=float)
    parser.add_argument("--mask-stale", type=float)
    parser.add_argument("--sam-offload", action="store_true")
    parser.add_argument("--mask-view", default="both", choices=VIEWS)
    parser.add_argument("--mask-opacity", type=float, default=.40)


def sam_settings(args, detector, *, stale=1.5, live=False):
    if not 0 <= args.mask_opacity <= 1:
        raise ValueError("Mask opacity must be between 0 and 1.")
    defaults = PROFILES[args.segment_profile]
    overrides = (args.max_objects, args.mask_history, args.mask_interval, args.redetect_interval)
    limits = [default if override is None else override for default, override in zip(defaults, overrides, strict=True)]
    device = args.sam_device or detector.device.type
    gpu = resolve_device(device).type == "cuda"
    default_stale = stale if gpu else max(10., stale)
    precision = args.sam_precision or ("amp-fp16" if live and gpu else "fp32")
    return Sam2Settings(detector.config.cache_dir, device,
                        precision, *limits, default_stale if args.mask_stale is None else args.mask_stale,
                        args.sam_offload)
