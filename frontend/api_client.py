import os
import requests


class APIClient:

    def __init__(self):

        self.base_url = os.getenv(
            "API_BASE_URL",
            "http://127.0.0.1:8000"
        ).rstrip("/")

    def health(self):

        response = requests.get(
            f"{self.base_url}/health",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    def readiness(self):

        response = requests.get(
            f"{self.base_url}/ready",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    def model_info(self):

        response = requests.get(
            f"{self.base_url}/model/info",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    def predict(self, customer):

        response = requests.post(
            f"{self.base_url}/predict",
            json=customer,
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    def predict_batch(self, customers):

        response = requests.post(
            f"{self.base_url}/predict/batch",
            json={"customers": customers},
            timeout=30
        )

        response.raise_for_status()

        return response.json()
