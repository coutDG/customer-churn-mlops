
import numpy as np
import pandas as pd

from churn.serving.schemas import (
    CustomerInput,
    PredictionResponse
)


class Predictor:

    def __init__(self, model, metadata):

        self.model = model

        self.metadata = metadata

        self.threshold = metadata[
            "prediction_threshold"
        ]

        self.version = metadata["model_version"]

    def predict_batch(
        self,
        customers: list[CustomerInput]
    ):

        # Convert Pydantic objects into DataFrame
        df = pd.DataFrame([
            customer.model_dump()
            for customer in customers
        ])

        # Ensure missing numerical values are represented
        # consistently with our training dataset
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"]
        ).astype(float)

        # Pipeline automatically applies preprocessing
        probabilities = self.model.predict_proba(df)[:, 1]

        predictions = (
            probabilities >= self.threshold
        ).astype(int)

        if not np.isfinite(probabilities).all():

            raise ValueError(
                "Model returned invalid probabilities"
            )

        results = []

        for prediction, probability in zip(
            predictions,
            probabilities
        ):

            results.append(
                PredictionResponse(
                    prediction=int(prediction),
                    churn_probability=float(probability),
                    prediction_threshold=self.threshold,
                    model_version=self.version
                )
            )

        return results

    def predict(self, customer: CustomerInput):

        return self.predict_batch([customer])[0]
