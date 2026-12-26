"""Lazy, thread-safe loader for the existing SafeVision YOLO checkpoint."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO

from app.core.config import MODEL_PATH


class ModelRegistry:
    def __init__(self, weights_path: Path = MODEL_PATH) -> None:
        self.weights_path = Path(weights_path)
        self._model: YOLO | None = None
        self._lock = threading.Lock()
        self.inference_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def get(self) -> YOLO:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                if not self.weights_path.is_file():
                    raise FileNotFoundError(f"YOLO weights not found: {self.weights_path}")
                self._model = YOLO(str(self.weights_path))
        return self._model

    def create_tracker_model(self) -> YOLO:
        """Each webcam session gets an isolated tracker state using the same weights."""
        if not self.weights_path.is_file():
            raise FileNotFoundError("The configured YOLO weights are unavailable.")
        return YOLO(str(self.weights_path))

    def info(self) -> dict[str, Any]:
        model = self.get()
        names = model.names
        classes = [str(names[k]) for k in sorted(names)]
        return {
            "status": "loaded", "model_name": "YOLOv8 Nano PPE",
            "task": str(getattr(model, "task", "detect")),
            "weights_file": self.weights_path.name, "num_classes": len(classes),
            "classes": classes, "device": self.device,
        }


model_registry = ModelRegistry()
