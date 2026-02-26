"""Classification inference service schemas."""

from pydantic import BaseModel


class ClassificationResponse(BaseModel):
    """Response model for classification prediction.

    Attributes:
        label (str): The top predicted class label.
        confidence (float): Probability (0-1) associated with the prediction.
        model_version (str): Identifier for the model version used for inference.
    """

    label: str
    confidence: float
    model_version: str
