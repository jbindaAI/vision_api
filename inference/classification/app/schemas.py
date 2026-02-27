"""Classification inference service schemas."""

from pydantic import BaseModel


class ClassificationResponse(BaseModel):
    """Response model for classification prediction.

    Attributes:
        label (str): The top predicted class label.
        confidence (float): Probability (0-1) associated with the prediction.
    """

    label: str
    confidence: float
