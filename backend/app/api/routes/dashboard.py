from datetime import date, timedelta

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.dependencies import current_user
from app.database.session import get_db
from app.models.analysis import Alert, Analysis, Site, User

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/summary")
def summary(_: User = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    rows = list(db.scalars(select(Analysis)).all())
    by_class = {name: 0 for name in ("Person", "Hardhat", "Safety Vest")}
    status_counts = {"conforme": 0, "a_verifier": 0}
    for row in rows:
        for name in by_class:
            by_class[name] += int(row.counts_by_class.get(name, 0))
        for item in row.result.get("assessments", []):
            if item.get("status") in status_counts:
                status_counts[item["status"]] += 1
        for item in row.result.get("tracked_people", {}).values():
            value = item.get("status")
            if value in status_counts:
                status_counts[value] += 1
    today = date.today()
    recent = db.execute(
        select(func.date(Analysis.created_at), func.count(Analysis.id))
        .where(Analysis.created_at >= today - timedelta(days=6))
        .group_by(func.date(Analysis.created_at))
    ).all()
    counts_by_day = {str(day): count for day, count in recent}
    timeline = [{"date": (today - timedelta(days=offset)).isoformat(), "analyses": counts_by_day.get(str(today - timedelta(days=offset)), 0)} for offset in range(6, -1, -1)]
    return {
        "analysis_count": len(rows),
        "detection_count": sum(row.total_detections for row in rows),
        "observed_people": sum(row.unique_persons for row in rows),
        "verified_people": status_counts["conforme"],
        "people_to_check": status_counts["a_verifier"],
        "pending_alerts": db.scalar(select(func.count()).select_from(Alert).where(Alert.status == "pending")) or 0,
        "active_sites": db.scalar(select(func.count()).select_from(Site).where(Site.active.is_(True))) or 0,
        "by_class": by_class,
        "timeline": timeline,
        "recent_analyses": [
            {"id": row.id, "source_name": row.source_name, "media_type": row.media_type, "site_id": row.site_id,
             "total_detections": row.total_detections, "unique_persons": row.unique_persons,
             "status": row.status, "created_at": row.created_at.isoformat() if row.created_at else None}
            for row in sorted(rows, key=lambda item: item.created_at or 0, reverse=True)[:8]
        ],
    }
