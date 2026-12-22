
import json
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold
)

from xgboost import XGBClassifier

from churn.configuration import (
    ConfigurationManager,
    PROJECT_ROOT
)

from churn.utils.logger import get_logger

from churn.utils.experiment_tracker import (
    setup_mlflow,
    get_git_commit,
    get_file_hash,
    log_artifact_if_exists
)


logger = get_logger(__name__)


class ModelTraining:

    def __init__(self, config, params):

        self.train_path = PROJECT_ROOT / config["train_path"]

        self.preprocessor_path = (
            PROJECT_ROOT / config["preprocessor_path"]
        )

        self.model_dir = PROJECT_ROOT / config["model_dir"]

        self.metrics_path = (
            PROJECT_ROOT / config["metrics_path"]
        )

        self.params = params

    def build_models(self, y_train):

        random_state = self.params["random_state"]

        # Handle class imbalance for XGBoost
        negative = int((y_train == 0).sum())
        positive = int((y_train == 1).sum())

        if positive == 0 or negative == 0:
            raise ValueError(
                "Training data must contain both classes"
            )

        scale_pos_weight = negative / positive

        return {
            "logistic_regression": LogisticRegression(
                **self.params["logistic_regression"],
                random_state=random_state
            ),

            "random_forest": RandomForestClassifier(
                **self.params["random_forest"],
                random_state=random_state,
                n_jobs=1
            ),

            "xgboost": XGBClassifier(
                **self.params["xgboost"],
                random_state=random_state,
                scale_pos_weight=scale_pos_weight,
                n_jobs=1
            )
        }

    def log_model_run(
        self,
        model_name,
        pipeline,
        X_train,
        y_train,
        cv_metrics,
        git_commit,
        dataset_hash,
        training_data_hash,
        model_path
    ):

        with mlflow.start_run(run_name=model_name):

            run_id = mlflow.active_run().info.run_id

            # -----------------------------
            # 1. Model and dataset tags
            # -----------------------------

            mlflow.set_tags({
                "model_name": model_name,
                "git_commit": git_commit,
                "dataset_sha256": dataset_hash,
                "training_data_sha256": training_data_hash,
                "model_status": "NOT_EVALUATED",
                "pipeline_stage": "model_training"
            })

            # -----------------------------
            # 2. Model hyperparameters
            # -----------------------------

            estimator = pipeline.named_steps["model"]

            mlflow.log_params(
                estimator.get_params()
            )

            mlflow.log_params({
                "cv_folds": self.params["cv_folds"],
                "selection_metric": self.params[
                    "selection_metric"
                ],
                "training_rows": len(X_train),
                "input_features": X_train.shape[1]
            })

            mlflow.log_metric(
                "training_churn_rate",
                float(y_train.mean())
            )

            # -----------------------------
            # 3. Cross-validation metrics
            # -----------------------------

            for metric_name, values in cv_metrics.items():

                mlflow.log_metric(
                    f"cv_{metric_name}_mean",
                    values["mean"]
                )

                mlflow.log_metric(
                    f"cv_{metric_name}_std",
                    values["std"]
                )

            # -----------------------------
            # 4. Model signature
            # -----------------------------

            sample = X_train.head(5)

            signature = infer_signature(
                sample,
                pipeline.predict(sample)
            )

            # -----------------------------
            # 5. Complete fitted ML pipeline
            # -----------------------------

            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                serialization_format="cloudpickle"
            )

            # -----------------------------
            # 6. Original Joblib model
            # -----------------------------

            mlflow.log_artifact(
                str(model_path),
                artifact_path="serialized_model"
            )

            # -----------------------------
            # 7. Fitted preprocessor
            # -----------------------------

            with tempfile.TemporaryDirectory() as temp_dir:

                fitted_preprocessor_path = (
                    Path(temp_dir) / "preprocessor.joblib"
                )

                joblib.dump(
                    pipeline.named_steps["preprocessor"],
                    fitted_preprocessor_path
                )

                mlflow.log_artifact(
                    str(fitted_preprocessor_path),
                    artifact_path="preprocessing"
                )

            # -----------------------------
            # 8. Cross-validation report
            # -----------------------------

            mlflow.log_dict(
                cv_metrics,
                "reports/cv_metrics.json"
            )

            # -----------------------------
            # 9. Data validation report
            # -----------------------------

            log_artifact_if_exists(
                PROJECT_ROOT
                / "artifacts/validation/report.json",
                artifact_path="reports/validation"
            )

            # -----------------------------
            # 10. Feature metadata
            # -----------------------------

            log_artifact_if_exists(
                PROJECT_ROOT
                / "artifacts/preprocessing/metadata.json",
                artifact_path="reports/preprocessing"
            )

            # -----------------------------
            # 11. Configuration snapshots
            # -----------------------------

            log_artifact_if_exists(
                PROJECT_ROOT / "params.yaml",
                artifact_path="configuration"
            )

            log_artifact_if_exists(
                PROJECT_ROOT / "configs/config.yaml",
                artifact_path="configuration"
            )

            log_artifact_if_exists(
                PROJECT_ROOT / "configs/schema.yaml",
                artifact_path="configuration"
            )

            logger.info(
                f"MLflow run created: {run_id}"
            )

            return {
                "run_id": run_id,
                "model_uri": model_info.model_uri
            }

    def run(self):

        logger.info("Model training started")

        try:

            # -----------------------------
            # Load training data
            # -----------------------------

            df = pd.read_csv(self.train_path)

            X_train = df.drop(columns=["Churn"])
            y_train = df["Churn"]

            preprocessor = joblib.load(
                self.preprocessor_path
            )

            models = self.build_models(y_train)

            self.model_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            self.metrics_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # -----------------------------
            # Cross-validation configuration
            # -----------------------------

            cv = StratifiedKFold(
                n_splits=self.params["cv_folds"],
                shuffle=True,
                random_state=self.params["random_state"]
            )

            scoring = [
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc"
            ]

            results = {}
            mlflow_runs = {}

            # -----------------------------
            # Initialize MLflow
            # -----------------------------

            setup_mlflow()

            git_commit = get_git_commit()

            dataset_hash = get_file_hash(
                PROJECT_ROOT / "data/source/customers.csv"
            )

            training_data_hash = get_file_hash(
                self.train_path
            )

            # -----------------------------
            # Train each candidate model
            # -----------------------------

            for name, model in models.items():

                logger.info(f"Training {name}")

                pipeline = Pipeline([
                    ("preprocessor", clone(preprocessor)),
                    ("model", model)
                ])

                # Cross-validation
                scores = cross_validate(
                    pipeline,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=-1,
                    error_score="raise"
                )

                metrics = {}

                for metric in scoring:

                    values = scores[f"test_{metric}"]

                    metrics[metric] = {
                        "mean": float(values.mean()),
                        "std": float(values.std())
                    }

                results[name] = metrics

                # Fit on complete training dataset
                pipeline.fit(X_train, y_train)

                # Save DVC-managed model
                model_path = (
                    self.model_dir / f"{name}.joblib"
                )

                joblib.dump(pipeline, model_path)

                # Log everything to MLflow
                run_info = self.log_model_run(
                    model_name=name,
                    pipeline=pipeline,
                    X_train=X_train,
                    y_train=y_train,
                    cv_metrics=metrics,
                    git_commit=git_commit,
                    dataset_hash=dataset_hash,
                    training_data_hash=training_data_hash,
                    model_path=model_path
                )

                mlflow_runs[name] = run_info

                logger.info(
                    f"{name} F1: "
                    f"{metrics['f1']['mean']:.4f}"
                )

                logger.info(
                    f"Model saved to {model_path}"
                )

            # -----------------------------
            # Select best candidate
            # -----------------------------

            selection_metric = self.params[
                "selection_metric"
            ]

            best_model = max(
                results,
                key=lambda name: results[name][
                    selection_metric
                ]["mean"]
            )

            # Update selection tags in MLflow
            client = mlflow.tracking.MlflowClient()

            for name, run_info in mlflow_runs.items():

                client.set_tag(
                    run_info["run_id"],
                    "selected_candidate",
                    str(name == best_model)
                )

            # -----------------------------
            # Save training report
            # -----------------------------

            report = {
                "selection_metric": selection_metric,
                "cv_folds": self.params["cv_folds"],
                "models": results,
                "best_candidate": best_model,
                "mlflow_runs": mlflow_runs
            }

            with open(
                self.metrics_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(report, file, indent=4)

            # Log complete comparison report
            for run_info in mlflow_runs.values():

                client.log_artifact(
                    run_info["run_id"],
                    str(self.metrics_path),
                    artifact_path="reports"
                )

            logger.info(
                f"Best candidate: {best_model}"
            )

            logger.info("Model training completed")

            return report

        except Exception:

            logger.exception("Model training failed")

            raise


if __name__ == "__main__":

    config = ConfigurationManager()

    training = ModelTraining(
        config.get_model_training_config(),
        config.get_model_training_params()
    )

    training.run()
