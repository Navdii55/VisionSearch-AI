import json
from pathlib import Path
from tempfile import mkdtemp

import cv2


def export_result(output_dir: Path, result: dict, canvas) -> Path:
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    success, encoded = cv2.imencode(".png", canvas)
    if not success:
        raise OSError("OpenCV could not encode the annotated image.")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="detection-", dir=output_dir))
    image_path = run_dir / "annotated.png"
    json_path = run_dir / "result.json"
    try:
        image_path.write_bytes(encoded.tobytes())
        json_path.write_text(payload, encoding="utf-8")
    except OSError:
        image_path.unlink(missing_ok=True)
        json_path.unlink(missing_ok=True)
        run_dir.rmdir()
        raise
    return run_dir
