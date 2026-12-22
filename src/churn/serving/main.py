import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from churn.serving.model_loader import ModelLoader
from churn.serving.predictor import Predictor
from churn.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerInput,
    PredictionResponse,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting inference server")

    loader = ModelLoader()

    model, metadata = loader.load()

    app.state.predictor = Predictor(model, metadata)

    logger.info("Inference server ready")

    try:
        yield

    finally:
        app.state.predictor = None

        logger.info("Inference server stopped")


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Customer churn inference service",
    version="1.0.0",
    lifespan=lifespan,
)


def get_predictor(request: Request):

    predictor = getattr(
        request.app.state,
        "predictor",
        None,
    )

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready",
        )

    return predictor


@app.get("/")
def root():

    return {
        "service": "Customer Churn Prediction API",
        "version": "1.0.0",
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
    }


@app.get("/ready")
def readiness(request: Request):

    predictor = get_predictor(request)

    return {
        "status": "ready",
        "model_version": predictor.version,
    }


@app.get("/model/info")
def model_info(request: Request):

    predictor = get_predictor(request)

    return {
        "model_name": predictor.metadata["model_name"],
        "model_version": predictor.version,
        "algorithm": predictor.metadata["algorithm"],
        "prediction_threshold": predictor.threshold,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    customer: CustomerInput,
    request: Request,
):

    predictor = get_predictor(request)

    try:
        return predictor.predict(customer)

    except Exception as error:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed",
        ) from error


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
):

    predictor = get_predictor(request)

    try:
        predictions = predictor.predict_batch(payload.customers)

        return BatchPredictionResponse(
            predictions=predictions,
            total_predictions=len(predictions),
        )

    except Exception as error:
        logger.exception("Batch prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed",
        ) from error
