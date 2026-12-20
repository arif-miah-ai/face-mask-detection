from pydantic import BaseModel, Field
from typing import Literal

ClassName = Literal["with_mask", "without_mask", "mask_weared_incorrect"]

class Detection(BaseModel):
    class_id: int = Field(ge=0, le=2)
    class_name: ClassName
    confidence: float = Field(ge=0, le=1)
    bbox_xyxy: tuple[float, float, float, float]

class Prediction(BaseModel):
    image_width: int
    image_height: int
    confidence_threshold: float
    inference_ms: float
    total_detections: int
    counts: dict[str, int]
    detections: list[Detection]
    annotated_image_base64: str | None = None
