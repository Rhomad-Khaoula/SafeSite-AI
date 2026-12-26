"""A session-scoped ByteTrack runner for consecutive local webcam frames."""

from __future__ import annotations

import numpy as np
from ultralytics import YOLO
import base64
import cv2


class ByteTrackSession:
    def __init__(self, model: YOLO, confidence: float = 0.25, image_size: int = 416) -> None:
        self.model = model
        self.confidence = confidence
        self.image_size = image_size
        self.unique_track_ids: set[int] = set()

    def track_frame(self, frame: np.ndarray, device: str = "cpu") -> tuple[dict, list[int]]:
        result = self.model.track(
            source=frame,
            tracker="bytetrack.yaml",
            persist=True,
            imgsz=self.image_size,
            conf=self.confidence,
            device=device,
            verbose=False,
        )[0]
        detections: list[dict] = []
        if result.boxes is not None:
            boxes = result.boxes
            track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
            for box, track_id in zip(boxes, track_ids):
                class_id = int(box.cls.item())
                class_name = str(result.names[class_id])
                person_track = int(track_id) if track_id is not None and class_name == "Person" else None
                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(float(box.conf.item()), 6),
                    "bbox_xyxy": [round(float(value), 2) for value in box.xyxy[0].tolist()],
                    "track_id": person_track,
                })
                if person_track is not None:
                    self.unique_track_ids.add(person_track)
        annotated = result.plot()
        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("Could not encode annotated webcam frame.")
        names = result.names.values() if hasattr(result.names, "values") else result.names
        payload = {
            "detections": detections,
            "annotated_image_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
            "counts_by_class": {str(name): sum(item["class_name"] == str(name) for item in detections) for name in names},
            "frame_width": int(frame.shape[1]), "frame_height": int(frame.shape[0]),
        }
        observed = sorted({int(item["track_id"]) for item in detections if item["track_id"] is not None})
        return payload, observed
