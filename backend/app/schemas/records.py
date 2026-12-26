from datetime import datetime

from pydantic import BaseModel, ConfigDict


class AnalysisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    site_id: int
    user_id: int
    source_name: str
    media_type: str
    status: str
    total_detections: int
    unique_persons: int
    counts_by_class: dict[str, int]
    result: dict
    annotated_path: str | None
    created_at: datetime
    ended_at: datetime | None


class AlertOut(BaseModel):
    id: int
    site_id: int
    site_name: str
    analysis_id: int
    track_id: int | None
    reason: str
    status: str
    created_at: datetime
    reviewed_at: datetime | None

