"""In-memory image validation, YOLO inference, and annotation encoding."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.ai.model_registry import ModelRegistry
from app.services.safety_analysis import associate_equipment

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png"}


class InvalidImageError(ValueError):
    pass


def detect_image(
    content: bytes, filename: str, confidence: float, image_size: int, registry: ModelRegistry
) -> dict[str, Any]:
    if Path(filename).suffix.lower() not in ALLOWED_SUFFIXES:
        raise InvalidImageError("Only JPG, JPEG, and PNG images are accepted.")
    if not content:
        raise InvalidImageError("The uploaded image is empty.")
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError("The uploaded file is not a valid image.")

    model = registry.get()
    started = time.perf_counter()
    with registry.inference_lock:
        result = model.predict(
            source=image, imgsz=image_size, conf=confidence,
            device=registry.device, verbose=False,
        )[0]
    inference_ms = (time.perf_counter() - started) * 1000
    names = result.names
    counts = {str(names[class_id]): 0 for class_id in sorted(names)}
    detections: list[dict[str, Any]] = []
    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = str(names[class_id])
            counts[class_name] = counts.get(class_name, 0) + 1
            detections.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(float(box.conf.item()), 6),
                "bbox_xyxy": [round(float(value), 2) for value in box.xyxy[0].tolist()],
            })

    annotated = result.plot()
    ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not encode the annotated image.")
    return {
        "filename": Path(filename).name,
        "image_width": int(image.shape[1]),
        "image_height": int(image.shape[0]),
        "inference_ms": round(inference_ms, 2),
        "detection_count": len(detections),
        "counts_by_class": counts,
        "detections": detections,
        "assessments": associate_equipment(detections),
        "annotated_image_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
        "annotated_image_mime_type": "image/jpeg",
    }
