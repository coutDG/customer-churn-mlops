# Customer Churn Prediction — End-to-End MLOps

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-13ADC7?logo=dvc&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![AWS](https://img.shields.io/badge/AWS_S3-FF9900?logo=amazonwebservices&logoColor=white)

An end-to-end machine learning system for predicting customer churn, built using modular architecture and industry-standard MLOps practices.

The project covers the complete machine learning development lifecycle, including data ingestion, schema validation, feature engineering, model training, experiment tracking, model registration, containerized inference and automated CI pipelines.

The training and inference environments are decoupled, allowing compatible model updates without rebuilding application Docker images.

---

## Table of Contents

- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Data Versioning and Reproducibility](#data-versioning-and-reproducibility)
- [Experiment Tracking](#experiment-tracking)
- [Model Registry and Deployment](#model-registry-and-deployment)
- [Installation](#installation)
- [Running the Pipeline](#running-the-pipeline)
- [API Documentation](#api-documentation)
- [Docker Containerization](#docker-containerization)
- [Continuous Integration](#continuous-integration)
- [Automated Testing](#automated-testing)
- [Future Improvements](#future-improvements)

---

## Project Overview

Customer churn is a significant business problem for subscription-based companies. Identifying customers likely to discontinue a service allows businesses to implement targeted retention strategies.

This project develops a binary classification system that predicts customer churn while emphasizing reproducibility, maintainability, automation and model lifecycle management.

### Key Features

- Modular and configuration-driven ML pipeline
- Automated data validation using Pandera
- Dataset and artifact versioning using DVC
- AWS S3 remote storage integration
- Reproducible pipeline orchestration
- Multi-model training and cross-validation
- MLflow experiment tracking and artifact logging
- Model Registry with candidate and champion aliases
- Independent model and application versioning
- FastAPI inference service
- Streamlit prediction dashboard
- Single and batch predictions
- Docker-based containerization
- Automated unit and integration testing
- GitHub Actions CI pipelines
- Automated Docker Hub image publishing

---

## System Architecture

### End-to-End Machine Learning Architecture

```mermaid
flowchart TD

    subgraph Data["Data Layer"]
        A[Source Dataset]
        B[Data Ingestion]
        C[Data Validation]
        D[Feature Engineering]

        A --> B --> C --> D
    end

    subgraph Training["Model Training"]
        E[Training Dataset]
        F[Testing Dataset]
        G[Logistic Regression]
        H[Random Forest]
        I[XGBoost]
        J[Cross-Validation Results]
        K[Best Candidate]
        L[Model Evaluation]

        E --> G & H & I
        G & H & I --> J
        J --> K --> L
        F --> L
    end

    D --> E & F

    subgraph Tracking["Experiment Tracking"]
        M[MLflow Tracking Server]
        N[(SQLite Metadata)]
        O[(Artifact Storage)]

        M --> N & O
    end

    J & L --> M

    subgraph Versioning["Data Versioning"]
        P[DVC]
        Q[(DVC Remote Storage)]
        R[Pipeline Lockfile]

        P --> Q & R
    end

    B & C & D & J -.-> P

    subgraph Registry["Model Lifecycle"]
        S{Acceptance Gate}
        T[Model Registry]
        U[Candidate]
        V[Champion]
        W[Model Export]

        S -->|Passed| T
        T --> U
        U -->|Approval| V
        V --> W
    end

    L --> S
    S -->|Failed| X[Reject Candidate]

    subgraph Serving["Inference Layer"]
        Y[Versioned Model Storage]
        Z[FastAPI Backend]
        AA[Streamlit Frontend]
        AB[End User]

        Y -->|Bind Mount| Z
        AA -->|REST API| Z
        Z -->|Predictions| AA
        AB --> AA
    end

    W --> Y
```

### Application Delivery Architecture

```mermaid
flowchart TD

    A[Developer] -->|Git Push| B[GitHub Repository]

    B --> C[GitHub Actions]

    C --> D[Ruff Code Quality]
    C --> E[Pytest]

    D & E --> F{Checks Passed?}

    F -->|No| G[Stop Workflow]
    F -->|Yes| H[Docker Build]

    H --> I[Backend Image]
    H --> J[Frontend Image]

    I & J --> K[Container Smoke Tests]

    K --> L{Healthy?}

    L -->|No| G
    L -->|Yes| M[Docker Hub Publishing]

    M --> N[Backend Repository]
    M --> O[Frontend Repository]
```

---

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Data Validation | Pandera |
| Machine Learning | Scikit-learn, XGBoost |
| Data Visualization | Matplotlib, Seaborn |
| Configuration Management | YAML |
| Source Code Versioning | Git, GitHub |
| Data Versioning | DVC |
| Remote Object Storage | AWS S3, Local DVC Remote |
| Pipeline Orchestration | DVC |
| Experiment Tracking | MLflow |
| Model Registry | MLflow Model Registry |
| Metadata Database | SQLite |
| Model Serialization | Joblib, Cloudpickle |
| Backend | FastAPI |
| API Validation | Pydantic |
| ASGI Server | Uvicorn |
| Frontend | Streamlit |
| Containerization | Docker |
| Multi-container Management | Docker Compose |
| Container Registry | Docker Hub |
| Automated Testing | Pytest, HTTPX |
| Code Quality | Ruff |
| CI Automation | GitHub Actions |

---

## Dataset

**IBM Telco Customer Churn Dataset**

[Download Dataset from Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

| Property | Value |
|---|---|
| Total Records | 7,043 |
| Total Columns | 21 |
| Input Features | 19 |
| Target Variable | Churn |
| Problem Type | Binary Classification |
| Training Samples | 5,634 |
| Testing Samples | 1,409 |

### Target Distribution

```mermaid
pie showData
    title Customer Churn Distribution
    "No Churn" : 5174
    "Churn" : 1869
```

The dataset contains approximately 73.46% non-churners and 26.54% churners.

Due to this class imbalance, F1-score is used as the primary model selection metric alongside precision, recall, accuracy and ROC-AUC.

---

## Project Structure

```text
customer-churn-mlops/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .dvc/
│
├── configs/
│   ├── config.yaml
│   └── schema.yaml
│
├── data/
│   ├── source/
│   ├── raw/
│   ├── validated/
│   └── processed/
│
├── artifacts/
│   ├── validation/
│   ├── preprocessing/
│   ├── models/
│   ├── evaluation/
│   └── registry/
│
├── deployment/
│   └── models/
│       ├── active.json
│       └── v1/
│           ├── pipeline.joblib
│           └── metadata.json
│
├── mlflow_storage/
│   ├── mlflow.db
│   └── artifacts/
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   └── churn/
│       ├── components/
│       │   ├── data_ingestion.py
│       │   ├── data_validation.py
│       │   ├── feature_engineering.py
│       │   ├── model_training.py
│       │   ├── model_evaluation.py
│       │   ├── model_registration.py
│       │   └── model_export.py
│       │
│       ├── serving/
│       │   ├── main.py
│       │   ├── schemas.py
│       │   ├── predictor.py
│       │   └── model_loader.py
│       │
│       ├── utils/
│       │   ├── logger.py
│       │   └── experiment_tracker.py
│       │
│       └── configuration.py
│
├── frontend/
│   ├── app.py
│   ├── api_client.py
│   └── requirements.txt
│
├── docker/
│   ├── Dockerfile.backend
│   └── Dockerfile.frontend
│
├── scripts/
│   └── create_ci_model.py
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   └── test_predictor.py
│   └── integration/
│       └── test_api.py
│
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── docker-compose.yaml
├── requirements.txt
├── requirements-serving.txt
├── requirements-ci.txt
├── pyproject.toml
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

Generated datasets, model binaries, experiment databases and deployment artifacts are excluded from Git.

---

## Machine Learning Pipeline

### 1. Data Ingestion

Retrieves the source dataset and creates an immutable-by-convention raw data snapshot for downstream processing.

- Configuration-driven file paths
- Centralized logging
- Exception handling
- Source file verification

### 2. Data Validation

Uses Pandera and a configurable YAML schema to enforce data quality.

Validation includes:

- Expected column names
- Data types
- Missing values
- Duplicate customer identifiers
- Non-negative numerical values
- Allowed categorical values
- Unexpected columns

Validation failures stop downstream pipeline execution and generate a JSON report.

### 3. Feature Engineering

- Removal of customer identifiers
- Binary target encoding
- Stratified 80/20 train-test splitting
- Median imputation
- Standard scaling
- One-hot encoding
- Binary feature passthrough

Scikit-learn's `ColumnTransformer` and `Pipeline` are used to encapsulate preprocessing.

```mermaid
flowchart TD
    A[Input Features] --> B[Numerical Features]
    A --> C[Categorical Features]
    A --> D[Binary Features]

    B --> E[Median Imputation]
    E --> F[Standard Scaling]

    C --> G[Most Frequent Imputation]
    G --> H[One-Hot Encoding]

    D --> I[Passthrough]

    F & H & I --> J[Combined Features]
    J --> K[Classifier]
```

The preprocessing template is fitted independently inside each cross-validation fold to prevent validation data leakage.

### 4. Model Training

Three classification algorithms are trained and compared.

| Model | Purpose |
|---|---|
| Logistic Regression | Establish a baseline |
| Random Forest | Capture nonlinear relationships |
| XGBoost | Gradient-boosted classification |

Training incorporates:

- Stratified 5-fold cross-validation
- Class imbalance handling
- Configuration-driven hyperparameters
- Mean and standard deviation of evaluation metrics
- Complete fitted pipeline serialization

### 5. Model Evaluation

The best candidate is selected using mean cross-validation F1-score and evaluated against an unseen test dataset.

| Metric | Minimum Acceptance Threshold |
|---|---:|
| Accuracy | 0.70 |
| Precision | 0.45 |
| Recall | 0.65 |
| F1-score | 0.60 |
| ROC-AUC | 0.75 |

Thresholds are configurable through `params.yaml`.

These values represent project acceptance criteria, not measured model performance.

Generated evaluation artifacts include:

- Confusion matrix
- ROC curve
- Classification report
- Evaluation metrics
- Acceptance status

---

## Data Versioning and Reproducibility

DVC manages dataset versions, pipeline dependencies and generated artifacts.

Git tracks source code, DVC metadata and configuration files, while DVC manages the underlying data content.

```mermaid
flowchart TD
    A[Dataset] --> B[DVC]

    B --> C[Metadata and Content Hash]
    B --> D[Actual File Content]

    C --> E[GitHub]
    D --> F[Local DVC Cache]
    F --> G[Remote Storage]
```

AWS S3 was integrated and tested as a DVC remote during development. A local remote is used for subsequent development to avoid ongoing cloud costs.

### Pipeline Stages

```mermaid
flowchart TD
    A[Data Ingestion] --> B[Data Validation]
    B --> C[Feature Engineering]
    C --> D[Model Training]
    C --> E[Model Evaluation]
    D --> E
```

### Common DVC Commands

| Command | Purpose |
|---|---|
| `dvc add` | Track datasets |
| `dvc repro` | Reproduce affected pipeline stages |
| `dvc dag` | Visualize pipeline dependencies |
| `dvc status` | Identify changed dependencies |
| `dvc push` | Upload cached artifacts |
| `dvc pull` | Retrieve versioned artifacts |
| `dvc checkout` | Restore tracked outputs |

DVC reuses unchanged outputs and cached execution results where possible.

---

## Experiment Tracking

MLflow is integrated directly into the training and evaluation components.

Each candidate model receives an independent experiment run.

### Logged Information

| Category | Information |
|---|---|
| Parameters | Model hyperparameters, CV folds |
| Metrics | Accuracy, precision, recall, F1, ROC-AUC |
| Version Tags | Git commit and dataset SHA-256 fingerprints |
| Models | Complete fitted Scikit-learn pipelines |
| Preprocessing | Fitted preprocessors |
| Configuration | YAML configuration snapshots |
| Reports | Validation, training and evaluation reports |
| Visualization | Confusion matrix and ROC curve |
| Metadata | Feature names and dataset information |

The evaluation component retrieves the selected model's MLflow run ID from the training report and associates held-out evaluation results with the same experiment run.

### MLflow Storage Architecture

```mermaid
flowchart TD
    A[Training Pipeline] --> B[MLflow Tracking Server]
    B --> C[(SQLite)]
    B --> D[(Local Artifact Storage)]
    C --> E[Metrics and Parameters]
    C --> F[Registry Metadata]
    D --> G[Models and Preprocessors]
    D --> H[Reports and Graphs]
```

---

## Model Registry and Deployment

The MLflow Model Registry manages model versions and lifecycle transitions.

```mermaid
flowchart TD
    A[Trained Model] --> B[Evaluation]
    B --> C{Acceptance Criteria Met?}
    C -->|No| D[Rejected]
    C -->|Yes| E[Register Model Version]
    E --> F[Candidate Alias]
    F -->|Manual Approval| G[Champion Alias]
    G --> H[Model Export]
    H --> I[Deployment Storage]
    I --> J[FastAPI Inference]
```

### Model Aliases

| Alias | Responsibility |
|---|---|
| `candidate` | Newly registered model awaiting approval |
| `champion` | Approved model selected for deployment |

### Decoupled Model Deployment

The approved model is exported independently of the application Docker image.

```text
deployment/models/
├── active.json
├── v1/
│   ├── pipeline.joblib
│   └── metadata.json
└── v2/
    ├── pipeline.joblib
    └── metadata.json
```

The deployment component performs:

- Champion alias resolution
- Model acceptance verification
- Model serialization
- SHA-256 integrity verification
- Version-specific artifact storage
- Atomic active-version updates

The backend loads the selected model once during application startup.

This architecture enables compatible model updates without rebuilding the application image and allows inference to continue without an active MLflow server.

---

## Installation

### Prerequisites

- Python 3.11
- Git
- Docker Desktop
- Docker Compose

The following commands use Windows Command Prompt.

### 1. Clone the repository

```cmd
git clone https://github.com/coutDG/customer-churn-mlops.git
cd customer-churn-mlops
```

### 2. Create a virtual environment

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### 4. Configure environment variables

Create a `.env` file in the project root.

```env
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
MLFLOW_EXPERIMENT_NAME=customer-churn-experiments
```

### 5. Prepare the dataset

If you have access to the configured DVC remote:

```cmd
dvc pull data/source/customers.csv.dvc
```

Otherwise, download the original dataset from Kaggle and place it at:

```text
data/source/customers.csv
```

A local DVC remote belonging to another machine will need to be reconfigured.

---

## Running the Pipeline

### Start MLflow

Open a separate terminal with the virtual environment activated.

```cmd
if not exist mlflow_storage mkdir mlflow_storage
```

```cmd
mlflow server --backend-store-uri sqlite:///mlflow_storage/mlflow.db --serve-artifacts --artifacts-destination ./mlflow_storage/artifacts --host 127.0.0.1 --port 5000
```

Access the MLflow dashboard at:

http://127.0.0.1:5000

### Execute the complete DVC pipeline

```cmd
dvc repro
```

### Visualize pipeline dependencies

```cmd
dvc dag
```

### Verify pipeline status

```cmd
dvc status
```

### Register the accepted model

```cmd
python -m churn.components.model_registration
```

Review the registered candidate in MLflow and assign the `champion` alias after approval.

### Export the approved model

```cmd
python -m churn.components.model_export
```

### Verify the active model

```cmd
type deployment\models\active.json
```

DVC-cached training reports may reference MLflow runs from a previous environment. If the local MLflow database does not contain those runs, reproduce training and evaluation with the MLflow server active.

```cmd
dvc repro --single-item --force model_training
dvc repro --single-item --force model_evaluation
```

---

## API Documentation

The backend is implemented using FastAPI and Pydantic.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Service health |
| GET | `/ready` | Model readiness |
| GET | `/model/info` | Loaded model information |
| POST | `/predict` | Single customer prediction |
| POST | `/predict/batch` | Batch predictions |
| GET | `/docs` | Interactive Swagger documentation |

### Start the Backend

```cmd
uvicorn churn.serving.main:app --host 127.0.0.1 --port 8000
```

### Example Prediction Request

```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 3,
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
  "MonthlyCharges": 95.5,
  "TotalCharges": 286.5
}
```

### Example Response

```json
{
  "prediction": 1,
  "churn_probability": 0.824,
  "prediction_threshold": 0.5,
  "model_version": "1"
}
```

The response is illustrative. Actual predictions depend on the deployed model and its configured threshold.

### Start the Frontend

```cmd
streamlit run frontend/app.py
```

### Application URLs

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| Swagger Documentation | http://localhost:8000/docs |
| MLflow Dashboard | http://localhost:5000 |

The frontend supports individual predictions, CSV uploads, batch inference and downloadable prediction results.

---

## Docker Containerization

The application is packaged into two independent Docker images.

- `churn-backend`
- `churn-frontend`

Each image contains its own runtime dependencies.

```mermaid
flowchart TD

    A[User Browser] -->|Port 8501| B

    subgraph Docker["Docker Compose Network"]
        B[Streamlit Container]
        C[FastAPI Container]

        B -->|backend:8000| C
    end

    D[Host Model Storage] -->|Read-only Bind Mount| C
```

### Build Images

```cmd
docker compose build
```

### Start Containers

```cmd
docker compose up -d
```

### Check Container Health

```cmd
docker compose ps
```

### View Logs

```cmd
docker compose logs -f
```

### Stop Containers

```cmd
docker compose down
```

### Model Updates Without Image Rebuilds

The exported model directory is mounted as a read-only volume.

```yaml
volumes:
  - ./deployment/models:/app/models:ro
```

After promoting a compatible model version:

```cmd
python -m churn.components.model_export
docker compose restart backend
```

The backend loads the updated model while retaining the same application image.

---

## Continuous Integration

GitHub Actions automates code quality checks, testing, Docker builds and container image publishing.

### Workflow Triggers

- Pushes to the `main` branch
- Pull requests targeting `main`
- Manual workflow execution

### CI Workflow

```mermaid
flowchart TD

    A[Git Push or Pull Request] --> B[GitHub Actions]

    B --> C[Ruff Linting]
    B --> D[Pytest]

    C --> E[Formatting Checks]
    D --> F[Coverage Report]

    E & F --> G[Build Docker Images]

    G --> H[Generate Temporary Test Model]

    H --> I[Start Docker Containers]

    I --> J[Health and Readiness Checks]

    J --> K{Successful Push to Main?}

    K -->|Yes| L[Authenticate with Docker Hub]
    L --> M[Publish Versioned Images]

    K -->|No| N[Finish Without Publishing]
```

### Docker Image Versioning

Images are published using two tags.

| Tag | Purpose |
|---|---|
| `latest` | Most recently published image |
| Git commit SHA | Traceability to a specific source revision |

### GitHub Actions Secrets

The following repository secrets are required for Docker Hub publishing.

| Secret | Description |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub access token with push permissions |

Credentials are supplied through GitHub Actions secrets and excluded from source control.

---

## Automated Testing

The project uses Pytest for unit and integration testing.

### Testing Strategy

| Test Type | Coverage |
|---|---|
| Unit testing | Prediction logic and threshold handling |
| API integration testing | FastAPI routes and response validation |
| Input validation testing | Missing fields and invalid categories |
| Batch testing | Empty batches and maximum batch limits |
| Container smoke testing | Container startup and service health |
| Static analysis | Ruff linting and formatting |

### Install Test Dependencies

```cmd
pip install -r requirements-ci.txt
```

### Execute Tests

```cmd
python -m pytest tests -v
```

### Generate Coverage Report

```cmd
python -m pytest tests --cov=churn.serving --cov-report=term-missing
```

### Code Quality Checks

```cmd
ruff check src frontend tests
ruff format --check src frontend tests
```

### Testing Without Production Models

Production model binaries are intentionally excluded from Git.

To maintain independent and reproducible CI testing:

- Pytest fixtures provide a mock classifier.
- Monkeypatching replaces the production model loader during API tests.
- GitHub Actions generates a temporary serialized classifier for container smoke testing.

These tests verify application behavior and container startup independently of MLflow availability. Real model performance is evaluated separately through the ML pipeline.

---

## Key Architectural Decisions

### Separation of Training and Inference

Training components and serving components are maintained independently. The inference service requires only the fitted model pipeline, compatible runtime dependencies and deployment metadata.

### Independent Model and Application Versioning

Application images are versioned through Git commit tags, while models are versioned through the MLflow Model Registry.

### Prevention of Data Leakage

Preprocessing transformations are fitted independently within each cross-validation fold using Scikit-learn pipelines.

### Configuration-Driven Development

Operational settings, schema definitions and training hyperparameters are maintained separately.

| File | Responsibility |
|---|---|
| `configs/config.yaml` | Operational paths and component configuration |
| `configs/schema.yaml` | Dataset validation rules |
| `params.yaml` | Training and evaluation parameters |
| `dvc.yaml` | Pipeline dependencies |
| `dvc.lock` | Recorded pipeline state |

### Reproducibility and Traceability

The project associates model experiments with:

- Git commit identifiers
- Dataset fingerprints
- Hyperparameters
- Cross-validation scores
- Evaluation reports
- MLflow run IDs
- Registered model versions
- Docker image tags

---

## Future Improvements

- [x] Modular ML pipeline
- [x] Automated schema validation
- [x] Dataset versioning with DVC
- [x] AWS S3 integration demonstration
- [x] Pipeline orchestration
- [x] MLflow experiment tracking
- [x] Model Registry and promotion
- [x] Independent model export
- [x] FastAPI inference service
- [x] Streamlit dashboard
- [x] Automated testing
- [x] Docker containerization
- [x] GitHub Actions continuous integration
- [x] Automated Docker Hub publishing
- [ ] Automated continuous deployment
- [ ] Automated continuous training
- [ ] Champion-challenger model comparison
- [ ] Automated model rollback
- [ ] AWS EC2 production deployment
- [ ] PostgreSQL-backed MLflow server
- [ ] Prometheus and Grafana monitoring
- [ ] Evidently data drift detection
- [ ] Infrastructure provisioning with Terraform
- [ ] Kubernetes-based deployment

---

## Project Status

The complete machine learning training and inference workflow has been implemented and tested locally. Automated CI checks, container builds, smoke tests and Docker Hub image publishing are operational.

Model registration, promotion, export and application deployment are currently manually triggered. Cloud production deployment and continuous monitoring are planned extensions.

---

## Author

**coutDG**

Built to explore production-oriented machine learning engineering, MLOps, reproducibility, containerization and automated software delivery.
