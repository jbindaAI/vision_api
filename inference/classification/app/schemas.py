"""Classification inference service schemas."""

from pydantic import BaseModel


class ClassificationResponse(BaseModel):
    label: str
    confidence: float
    model_version: str
