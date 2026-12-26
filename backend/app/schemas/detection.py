from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    class_id: int = Field(ge=0)
    class_name: str
    confidence: float = Field(ge=0, le=1)
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)


class ImageDetectionResponse(BaseModel):
    analysis_id: int
    site_id: int
    filename: str
    image_width: int
    image_height: int
    inference_ms: float
    detection_count: int
    counts_by_class: dict[str, int]
    detections: list[DetectionItem]
    assessments: list[dict]
    annotated_image_base64: str
    annotated_image_mime_type: str = "image/jpeg"
