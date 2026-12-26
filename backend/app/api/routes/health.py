from fastapi import APIRouter
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from sqlalchemy.orm import Session
from fastapi import Depends

from app.database.session import get_db
from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)) -> HealthResponse:
    try:
        db.execute(text("select 1"))
        return HealthResponse(status="ok", service="safesite-api", database="connected")
    except SQLAlchemyError:
        return HealthResponse(status="degraded", service="safesite-api", database="disconnected")
