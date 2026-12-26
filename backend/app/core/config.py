"""Centralized settings for the local SafeSite API."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "outputs" / "SafeVision_rapatrie" / "best_ppe_yolov8n_416.pt"


def _csv_env(name: str, default: str) -> list[str]:
    return [part.strip().rstrip("/") for part in os.getenv(name, default).split(",") if part.strip()]


MODEL_PATH = Path(os.getenv("SAFESITE_MODEL_PATH", str(DEFAULT_MODEL_PATH))).expanduser()
CORS_ORIGINS = _csv_env("SAFESITE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
MAX_IMAGE_BYTES = int(os.getenv("SAFESITE_MAX_IMAGE_MB", "10")) * 1024 * 1024
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://safesite:safesite@localhost:5432/safesite")
JWT_SECRET = os.getenv("SAFESITE_JWT_SECRET") or secrets.token_urlsafe(48)
JWT_EXPIRE_MINUTES = int(os.getenv("SAFESITE_JWT_EXPIRE_MINUTES", "480"))
STORAGE_DIR = Path(os.getenv("SAFESITE_STORAGE_DIR", str(Path(__file__).resolve().parents[2] / "storage")))
