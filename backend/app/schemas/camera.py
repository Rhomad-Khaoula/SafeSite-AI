from pydantic import BaseModel, Field


class CameraSessionCreate(BaseModel):
    site_id: int
    confidence: float = Field(default=0.25, ge=0.05, le=0.9)
    image_size: int = Field(default=416, ge=320, le=1280)


class CameraSessionOut(BaseModel):
    session_id: int
    status: str
    unique_persons: int

