from fastapi import APIRouter, HTTPException

from app.ai.model_registry import model_registry
from app.schemas.model_info import ModelInfoResponse

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    try:
        return ModelInfoResponse(**model_registry.info())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="The configured YOLO weights are unavailable.") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"YOLO model could not be loaded: {exc}") from exc
