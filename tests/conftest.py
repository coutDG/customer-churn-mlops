import numpy as np
import pytest
from fastapi.testclient import TestClient

from churn.serving.main import app
from churn.serving.model_loader import ModelLoader
from churn.serving.predictor import Predictor


class FakeModel:
    def predict_proba(self, df):

        return np.array([[0.2, 0.8] for _ in range(len(df))])


@pytest.fixture
def sample_customer():

    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 80.5,
        "TotalCharges": 966.0,
    }


@pytest.fixture
def model_metadata():

    return {
        "model_name": "customer-churn-model",
        "model_version": "1",
        "algorithm": "fake_model",
        "prediction_threshold": 0.5,
    }


@pytest.fixture
def predictor(model_metadata):

    return Predictor(FakeModel(), model_metadata)


@pytest.fixture
def client(monkeypatch, model_metadata):

    def fake_load(self):

        return FakeModel(), model_metadata

    monkeypatch.setattr(ModelLoader, "load", fake_load)

    with TestClient(app) as test_client:
        yield test_client
