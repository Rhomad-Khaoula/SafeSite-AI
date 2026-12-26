from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import current_user
from app.database.session import get_db
from app.models.analysis import Analysis, Site, User
from app.schemas.records import AnalysisOut
from app.services.storage import annotated_file

router = APIRouter(prefix="/history", tags=["historique"])


@router.get("", response_model=list[AnalysisOut])
def history(site_id: int | None = None, media_type: str | None = None, limit: int = Query(100, ge=1, le=500), _: User = Depends(current_user), db: Session = Depends(get_db)) -> list[Analysis]:
    statement = select(Analysis).order_by(Analysis.created_at.desc()).limit(limit)
    if site_id is not None:
        statement = statement.where(Analysis.site_id == site_id)
    if media_type is not None:
        if media_type not in {"image", "camera"}:
            raise HTTPException(422, "media_type doit être image ou camera.")
        statement = statement.where(Analysis.media_type == media_type)
    return list(db.scalars(statement).all())


@router.get("/{analysis_id}", response_model=AnalysisOut)
def analysis_detail(analysis_id: int, _: User = Depends(current_user), db: Session = Depends(get_db)) -> Analysis:
    item = db.get(Analysis, analysis_id)
    if item is None:
        raise HTTPException(404, "Analyse introuvable.")
    return item


@router.get("/{analysis_id}/annotated")
def annotated_image(analysis_id: int, _: User = Depends(current_user), db: Session = Depends(get_db)) -> FileResponse:
    item = db.get(Analysis, analysis_id)
    if item is None or not item.annotated_path:
        raise HTTPException(404, "Aucune image annotée pour cette analyse.")
    try:
        image_path = annotated_file(item.annotated_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Image annotée indisponible.") from exc
    return FileResponse(image_path, media_type="image/jpeg", filename=Path(item.source_name).stem + "_safesite.jpg")

