from contextlib import asynccontextmanager
import logging
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.predict import HeartDiseasePredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("heart-disease-api")

REQUEST_COUNT = Counter(
    "api_http_requests_total",
    "Total HTTP requests received",
    ["method", "endpoint", "status_code"],
)
PREDICTION_COUNT = Counter(
    "heart_disease_predictions_total",
    "Total predictions returned by class",
    ["prediction"],
)
REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds",
    "HTTP request latency in seconds",
    ["endpoint"],
)

predictor: HeartDiseasePredictor | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global predictor
    predictor = HeartDiseasePredictor()
    logger.info(
        "Loaded model '%s' successfully.",
        predictor.metadata.get("best_model_name", "model"),
    )
    yield


app = FastAPI(
    title="Heart Disease Risk Prediction API",
    description="MLOps API for predicting heart disease risk with logging and Prometheus metrics.",
    version="1.0.0",
    lifespan=lifespan,
)