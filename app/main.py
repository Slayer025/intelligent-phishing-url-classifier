"""FastAPI application entry point for the Intelligent Phishing URL Classifier."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.predictor import (
    InvalidTextPredictionError,
    InvalidURLPredictionError,
    ModelNotLoadedError,
    PhishingPredictor,
)
from app.schemas import (
    EmailPredictRequest,
    ErrorResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TextPredictRequest,
    TextPredictResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

predictor = PhishingPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the ML model on startup; release resources on shutdown."""
    try:
        predictor.load()
        logger.info("Phishing model loaded successfully.")
    except ModelNotLoadedError as exc:
        logger.warning("Model not loaded at startup: %s", exc)

    yield

    logger.info("Shutting down Intelligent Phishing URL Classifier API.")


app = FastAPI(
    title="Intelligent Phishing URL Classifier",
    description=(
        "Classify URLs, email content, and free-form text as phishing or legitimate "
        "using structural URL features, NLP heuristics, and scikit-learn."
    ),
    version="2.0.0",
    lifespan=lifespan,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
)


@app.exception_handler(InvalidURLPredictionError)
async def handle_invalid_url(request: Request, exc: InvalidURLPredictionError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=ErrorResponse(detail=str(exc)).model_dump(),
    )


@app.exception_handler(InvalidTextPredictionError)
async def handle_invalid_text(request: Request, exc: InvalidTextPredictionError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=ErrorResponse(detail=str(exc)).model_dump(),
    )


@app.exception_handler(ModelNotLoadedError)
async def handle_model_not_loaded(request: Request, exc: ModelNotLoadedError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorResponse(detail=str(exc)).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    first_error = errors[0] if errors else {}
    message = first_error.get("msg", "Invalid request payload")
    location = first_error.get("loc", ())
    field = ".".join(str(part) for part in location if part != "body")
    detail = f"{field}: {message}" if field else message

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=ErrorResponse(detail=detail).model_dump(),
    )


@app.get("/health", response_model=HealthResponse, tags=["system"], summary="Health check")
def health_check() -> HealthResponse:
    """Return service liveness status."""
    return HealthResponse()


@app.post("/predict", response_model=PredictResponse, tags=["inference"], summary="Classify a URL")
def predict(payload: PredictRequest) -> PredictResponse:
    """Classify a single URL as phishing or legitimate."""
    result = predictor.predict_url(payload.url)
    return PredictResponse(**result)


@app.post(
    "/predict/text",
    response_model=TextPredictResponse,
    tags=["inference"],
    summary="Classify text content",
)
def predict_text(payload: TextPredictRequest) -> TextPredictResponse:
    """Extract URLs from text, classify them, and score NLP phishing signals."""
    result = predictor.predict_text(payload.text, input_type="text")
    return TextPredictResponse(**result)


@app.post(
    "/predict/email",
    response_model=TextPredictResponse,
    tags=["inference"],
    summary="Classify email content",
)
def predict_email(payload: EmailPredictRequest) -> TextPredictResponse:
    """Parse HTML email content with BeautifulSoup and classify phishing risk."""
    result = predictor.predict_email(payload.text)
    return TextPredictResponse(**result)
