import pytest

from churn.serving.schemas import CustomerInput


def test_single_prediction(predictor, sample_customer):

    customer = CustomerInput(**sample_customer)

    result = predictor.predict(customer)

    assert result.prediction == 1

    assert result.churn_probability == pytest.approx(0.8)

    assert result.model_version == "1"


def test_prediction_threshold(predictor, sample_customer):

    predictor.threshold = 0.9

    customer = CustomerInput(**sample_customer)

    result = predictor.predict(customer)

    assert result.prediction == 0


def test_threshold_boundary(predictor, sample_customer):

    predictor.threshold = 0.8

    customer = CustomerInput(**sample_customer)

    result = predictor.predict(customer)

    assert result.prediction == 1


def test_batch_prediction(predictor, sample_customer):

    customer = CustomerInput(**sample_customer)

    results = predictor.predict_batch([customer, customer, customer])

    assert len(results) == 3

    assert all(result.prediction == 1 for result in results)


def test_missing_total_charges(predictor, sample_customer):

    sample_customer["TotalCharges"] = None

    customer = CustomerInput(**sample_customer)

    result = predictor.predict(customer)

    assert result.prediction == 1
