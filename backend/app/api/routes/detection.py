from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.ai.model_registry import model_registry
from app.api.dependencies import current_user
from app.core.config import MAX_IMAGE_BYTES
from app.database.session import get_db
from app.models.analysis import Alert, Analysis, Site, User
from app.schemas.detection import ImageDetectionResponse
from app.services.detection_service import InvalidImageError, detect_image
from app.services.storage import save_annotated_jpeg

router = APIRouter(prefix="/detection", tags=["detection"])


@router.post("/image", response_model=ImageDetectionResponse)
def image_detection(
    file: UploadFile = File(...),
    confidence: float = Form(0.25, ge=0.01, le=0.99),
    image_size: int = Form(416, ge=320, le=1280),
    site_id: int = Form(...),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
) -> ImageDetectionResponse:
    if file.filename is None:
        raise HTTPException(status_code=400, detail="A filename is required.")
    if file.content_type not in {"image/jpeg", "image/png", "image/jpg", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="Upload a JPG or PNG image.")
    content = file.file.read(MAX_IMAGE_BYTES + 1)
    file.file.close()
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.")
    site = db.get(Site, site_id)
    if site is None or not site.active:
        raise HTTPException(status_code=404, detail="Site actif introuvable.")
    try:
        result = detect_image(content, file.filename, confidence, image_size, model_registry)
        relative_path, _ = save_annotated_jpeg(result["annotated_image_base64"])
        analysis = Analysis(
            site_id=site.id, user_id=user.id, source_name=result["filename"], media_type="image", status="completed",
            total_detections=result["detection_count"], unique_persons=len(result["assessments"]),
            counts_by_class=result["counts_by_class"],
            result={"inference_ms": result["inference_ms"], "detections": result["detections"], "assessments": result["assessments"]},
            annotated_path=relative_path,
        )
        db.add(analysis)
        db.flush()
        for assessment in result["assessments"]:
            if assessment["status"] == "a_verifier":
                db.add(Alert(site_id=site.id, analysis_id=analysis.id, reason=assessment["reason"], status="pending"))
        db.commit()
        result["analysis_id"] = analysis.id
        result["site_id"] = site.id
        return ImageDetectionResponse(**result)
    except InvalidImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="The configured YOLO weights are unavailable.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image inference failed: {exc}") from exc
