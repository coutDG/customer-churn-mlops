
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


YesNo = Literal["Yes", "No"]

InternetOption = Literal[
    "Yes",
    "No",
    "No internet service"
]


class CustomerInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    gender: Literal["Male", "Female"]

    SeniorCitizen: Literal[0, 1]

    Partner: YesNo

    Dependents: YesNo

    tenure: int = Field(ge=0)

    PhoneService: YesNo

    MultipleLines: Literal[
        "Yes",
        "No",
        "No phone service"
    ]

    InternetService: Literal[
        "DSL",
        "Fiber optic",
        "No"
    ]

    OnlineSecurity: InternetOption

    OnlineBackup: InternetOption

    DeviceProtection: InternetOption

    TechSupport: InternetOption

    StreamingTV: InternetOption

    StreamingMovies: InternetOption

    Contract: Literal[
        "Month-to-month",
        "One year",
        "Two year"
    ]

    PaperlessBilling: YesNo

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    TotalCharges: float | None = Field(
        ge=0,
        allow_inf_nan=False
    )


class PredictionResponse(BaseModel):

    prediction: Literal[0, 1]

    churn_probability: float = Field(ge=0, le=1)

    prediction_threshold: float

    model_version: str


class BatchPredictionRequest(BaseModel):

    customers: list[CustomerInput] = Field(
        min_length=1,
        max_length=100
    )


class BatchPredictionResponse(BaseModel):

    predictions: list[PredictionResponse]

    total_predictions: int
