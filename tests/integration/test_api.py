def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_readiness(client):

    response = client.get("/ready")

    assert response.status_code == 200

    assert response.json()["status"] == "ready"


def test_model_info(client):

    response = client.get("/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_version"] == "1"

    assert data["algorithm"] == "fake_model"


def test_prediction(client, sample_customer):

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] == 1

    assert data["churn_probability"] == 0.8

    assert data["prediction_threshold"] == 0.5


def test_negative_tenure(client, sample_customer):

    sample_customer["tenure"] = -10

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 422


def test_missing_feature(client, sample_customer):

    del sample_customer["gender"]

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 422


def test_invalid_category(client, sample_customer):

    sample_customer["Contract"] = "Invalid"

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 422


def test_batch_prediction(client, sample_customer):

    payload = {"customers": [sample_customer, sample_customer]}

    response = client.post("/predict/batch", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["total_predictions"] == 2

    assert len(data["predictions"]) == 2


def test_empty_batch(client):

    response = client.post("/predict/batch", json={"customers": []})

    assert response.status_code == 422


def test_oversized_batch(client, sample_customer):

    response = client.post(
        "/predict/batch", json={"customers": [sample_customer] * 101}
    )

    assert response.status_code == 422
