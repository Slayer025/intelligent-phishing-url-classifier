"""Pydantic schemas for API request and response validation."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

PredictionLabel = Literal["phishing", "legitimate"]


class PredictRequest(BaseModel):
    """Input payload for URL classification."""

    url: str = Field(
        ...,
        min_length=1,
        max_length=2048,
        description="The URL to classify as phishing or legitimate.",
        examples=["https://example.com"],
    )

    @field_validator("url", mode="before")
    @classmethod
    def strip_whitespace(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("url")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("url must not be empty")
        return value


class PredictResponse(BaseModel):
    """Classification result returned by the prediction endpoint."""

    url: str
    prediction: PredictionLabel
    risk_score: int = Field(..., ge=0, le=100, examples=[7])
    probability: float = Field(..., ge=0.0, le=1.0, examples=[0.07])


class TextPredictRequest(BaseModel):
    """Input payload for text/email classification."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=50_000,
        description="Suspicious text or email body (plain text or HTML).",
    )

    @field_validator("text", mode="before")
    @classmethod
    def strip_whitespace(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("text")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("text must not be empty")
        return value


class EmailPredictRequest(TextPredictRequest):
    """Input payload for HTML or plain-text email classification."""


class UrlPredictionItem(BaseModel):
    """Per-URL prediction extracted from text/email."""

    url: str
    prediction: PredictionLabel
    risk_score: int = Field(..., ge=0, le=100)
    probability: float = Field(..., ge=0.0, le=1.0)


class TextPredictResponse(BaseModel):
    """Classification result for text or email input."""

    input_type: Literal["text", "email"]
    prediction: PredictionLabel
    risk_score: int = Field(..., ge=0, le=100)
    probability: float = Field(..., ge=0.0, le=1.0)
    text_risk_score: int = Field(..., ge=0, le=100)
    extracted_urls: list[str]
    url_predictions: list[UrlPredictionItem]


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["healthy"] = Field(default="healthy", examples=["healthy"])


class ErrorResponse(BaseModel):
    """Standard error payload."""

    detail: str = Field(..., description="Human-readable error message.")
