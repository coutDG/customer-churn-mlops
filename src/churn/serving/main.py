
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from churn.configuration import ConfigurationManager

from churn.utils.logger import get_logger

from churn.serving.model_loader import ModelLoader

from churn.serving.predictor import Predictor

from churn.serving.schemas import (
    CustomerInput,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting inference server")

    config = ConfigurationManager()

    loader = ModelLoader(
        config.get_model_serving_config()
    )

    model, metadata = loader.load()

    app.state.predictor = Predictor(
        model,
        metadata
    )

    logger.info("Inference server ready")

    try:

        yield

    finally:

        app.state.predictor = None

        logger.info("Inference server shutting down")


app = FastAPI(
    title="Customer Churn Prediction API",
    description="ML-powered customer churn prediction",
    version="1.0.0",
    lifespan=lifespan
)


def get_predictor(request: Request):

    predictor = getattr(
        request.app.state,
        "predictor",
        None
    )

    if predictor is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not ready"
        )

    return predictor


@app.get("/")
def root():

    return {
        "service": "Customer Churn Prediction API",
        "version": "1.0.0"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


@app.get("/ready")
def readiness(request: Request):

    predictor = get_predictor(request)

    return {
        "status": "ready",
        "model_version": predictor.version
    }


@app.get("/model/info")
def model_info(request: Request):

    predictor = get_predictor(request)

    return predictor.metadata


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    customer: CustomerInput,
    request: Request
):

    predictor = get_predictor(request)

    try:

        return predictor.predict(customer)

    except Exception:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse
)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request
):

    predictor = get_predictor(request)

    try:

        predictions = predictor.predict_batch(
            payload.customers
        )

        return BatchPredictionResponse(
            predictions=predictions,
            total_predictions=len(predictions)
        )

    except Exception:

        logger.exception("Batch prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed"
        )
