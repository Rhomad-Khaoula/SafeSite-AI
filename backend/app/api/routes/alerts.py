from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import current_user
from app.database.session import get_db
from app.models.analysis import Alert, Site, User
from app.schemas.records import AlertOut

router = APIRouter(prefix="/alerts", tags=["alertes"])


@router.get("", response_model=list[AlertOut])
def list_alerts(status_filter: str | None = None, site_id: int | None = None, limit: int = 200, _: User = Depends(current_user), db: Session = Depends(get_db)) -> list[dict]:
    statement = select(Alert, Site.name).join(Site, Site.id == Alert.site_id).order_by(Alert.created_at.desc()).limit(max(1, min(limit, 500)))
    if status_filter is not None:
        if status_filter not in {"pending", "verified"}:
            raise HTTPException(422, "status_filter doit être pending ou verified.")
        statement = statement.where(Alert.status == status_filter)
    if site_id is not None:
        statement = statement.where(Alert.site_id == site_id)
    return [
        {"id": alert.id, "site_id": alert.site_id, "site_name": site_name, "analysis_id": alert.analysis_id,
         "track_id": alert.track_id, "reason": alert.reason, "status": alert.status,
         "created_at": alert.created_at, "reviewed_at": alert.reviewed_at}
        for alert, site_name in db.execute(statement).all()
    ]


@router.patch("/{alert_id}/verify", response_model=AlertOut)
def verify_alert(alert_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(404, "Alerte introuvable.")
    alert.status = "verified"
    alert.reviewed_by = user.id
    alert.reviewed_at = datetime.now(timezone.utc)
    db.commit()
    site_name = db.scalar(select(Site.name).where(Site.id == alert.site_id))
    return {"id": alert.id, "site_id": alert.site_id, "site_name": site_name, "analysis_id": alert.analysis_id,
            "track_id": alert.track_id, "reason": alert.reason, "status": alert.status,
            "created_at": alert.created_at, "reviewed_at": alert.reviewed_at}

