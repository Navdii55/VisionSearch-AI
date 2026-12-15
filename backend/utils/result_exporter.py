import json
from pathlib import Path
from tempfile import mkdtemp

import cv2


def export_result(output_dir: Path, result: dict, canvas, *, images=None) -> Path:
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    artifacts = {"annotated.png": canvas, **(images or {})}
    if any(Path(name).name != name or not name.endswith(".png") for name in artifacts):
        raise ValueError("Exported images must use plain PNG file names.")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="detection-", dir=output_dir))
    json_path = run_dir / "result.json"
    try:
        for name, image in artifacts.items():
            success, encoded = cv2.imencode(".png", image)
            if not success:
                raise OSError(f"OpenCV could not encode {name}.")
            (run_dir / name).write_bytes(encoded.tobytes())
        json_path.write_text(payload, encoding="utf-8")
    except (OSError, cv2.error):
        for name in artifacts:
            (run_dir / name).unlink(missing_ok=True)
        json_path.unlink(missing_ok=True)
        run_dir.rmdir()
        raise
    return run_dir
