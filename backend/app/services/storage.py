import base64
import uuid
from pathlib import Path

from app.core.config import STORAGE_DIR


def save_annotated_jpeg(image_base64: str) -> tuple[str, Path]:
    folder = STORAGE_DIR / "analyses"
    folder.mkdir(parents=True, exist_ok=True)
    relative = f"analyses/{uuid.uuid4().hex}.jpg"
    target = STORAGE_DIR / relative
    target.write_bytes(base64.b64decode(image_base64, validate=True))
    return relative, target


def annotated_file(relative_path: str) -> Path:
    base = STORAGE_DIR.resolve()
    target = (STORAGE_DIR / relative_path).resolve()
    if base not in target.parents or not target.is_file():
        raise FileNotFoundError("Annotated image unavailable.")
    return target
