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

app = FastAPI(
    title="Heart Disease Risk Prediction API",
    description="MLOps API for predicting heart disease risk with logging and Prometheus metrics.",
    version="1.0.0",
)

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


class PatientFeatures(BaseModel):
    age: float = Field(..., ge=0, le=120, description="Age in years")
    sex: float = Field(..., description="Sex (1 = male, 0 = female)")
    cp: float = Field(..., description="Chest pain type (1-4)")
    trestbps: float = Field(..., ge=50, le=260, description="Resting blood pressure (mm Hg)")
    chol: float = Field(..., ge=50, le=700, description="Serum cholesterol (mg/dl)")
    fbs: float = Field(..., description="Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)")
    restecg: float = Field(..., description="Resting ECG results (0, 1, 2)")
    thalach: float = Field(..., ge=40, le=250, description="Maximum heart rate achieved")
    exang: float = Field(..., description="Exercise induced angina (1 = yes, 0 = no)")
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="ST depression induced by exercise")
    slope: float = Field(..., description="Slope of peak exercise ST segment (1, 2, 3)")
    ca: float | None = Field(None, description="Number of major vessels colored by fluoroscopy (0-3)")
    thal: float | None = Field(None, description="Thalassemia (3 = normal, 6 = fixed defect, 7 = reversible defect)")


class PredictionResponse(BaseModel):
    prediction: int
    diagnosis: str
    confidence: float
    probability_heart_disease: float
    model_name: str


@app.on_event("startup")
def load_model() -> None:
    global predictor
    predictor = HeartDiseasePredictor()
    logger.info("Loaded model '%s' successfully.", predictor.metadata.get("best_model_name", "model"))


@app.middleware("http")
async def log_and_monitor_requests(request: Request, call_next):
    start_time = time.perf_counter()
    endpoint = request.url.path
    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception:
        status_code = 500
        duration = time.perf_counter() - start_time
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
        REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status_code=str(status_code)).inc()
        logger.exception("Unhandled error on %s %s", request.method, endpoint)
        raise

    duration = time.perf_counter() - start_time
    REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)
    REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status_code=str(status_code)).inc()
    logger.info(
        "method=%s path=%s status=%s duration=%.4fs",
        request.method,
        endpoint,
        status_code,
        duration,
    )
    return response


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "healthy",
        "model_loaded": predictor is not None,
        "model_name": predictor.metadata.get("best_model_name") if predictor else None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_heart_disease(payload: PatientFeatures) -> PredictionResponse:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    try:
        result = predictor.predict_single(payload.model_dump())
        PREDICTION_COUNT.labels(prediction=str(result["prediction"])).inc()
        logger.info("Prediction made: %s", result)
        return PredictionResponse(**result)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)