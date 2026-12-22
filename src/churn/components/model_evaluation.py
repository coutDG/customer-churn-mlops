
import json

import joblib
import pandas as pd
import mlflow
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from churn.configuration import (
    ConfigurationManager,
    PROJECT_ROOT
)

from churn.utils.logger import get_logger

from churn.utils.experiment_tracker import (
    setup_mlflow,
    get_file_hash
)


logger = get_logger(__name__)


class ModelEvaluation:

    def __init__(self, config, params):

        self.test_path = (
            PROJECT_ROOT / config["test_path"]
        )

        self.model_dir = (
            PROJECT_ROOT / config["model_dir"]
        )

        self.training_metrics_path = (
            PROJECT_ROOT / config["training_metrics_path"]
        )

        self.evaluation_dir = (
            PROJECT_ROOT / config["evaluation_dir"]
        )

        self.params = params

        self.prediction_threshold = params[
            "prediction_threshold"
        ]

        self.thresholds = params["thresholds"]

    def save_json(self, data, path):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(data, file, indent=4)

    def calculate_metrics(
        self,
        y_test,
        y_pred,
        y_prob
    ):

        return {
            "accuracy": float(
                accuracy_score(y_test, y_pred)
            ),

            "precision": float(
                precision_score(
                    y_test,
                    y_pred,
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_test,
                    y_pred,
                    zero_division=0
                )
            ),

            "f1": float(
                f1_score(
                    y_test,
                    y_pred,
                    zero_division=0
                )
            ),

            "roc_auc": float(
                roc_auc_score(y_test, y_prob)
            )
        }

    def check_thresholds(self, metrics):

        threshold_checks = {}

        for metric_name, required in self.thresholds.items():

            actual = metrics[metric_name]

            threshold_checks[metric_name] = {
                "actual": actual,
                "required": required,
                "passed": bool(actual >= required)
            }

        accepted = all(
            check["passed"]
            for check in threshold_checks.values()
        )

        return threshold_checks, accepted

    def save_plots(
        self,
        y_test,
        y_pred,
        y_prob
    ):

        # -----------------------------
        # Confusion matrix
        # -----------------------------

        fig, ax = plt.subplots(figsize=(7, 6))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            display_labels=["No Churn", "Churn"],
            cmap="Blues",
            ax=ax
        )

        ax.set_title("Customer Churn Confusion Matrix")

        fig.tight_layout()

        fig.savefig(
            self.evaluation_dir / "confusion_matrix.png",
            dpi=150
        )

        plt.close(fig)

        # -----------------------------
        # ROC curve
        # -----------------------------

        fig, ax = plt.subplots(figsize=(7, 6))

        RocCurveDisplay.from_predictions(
            y_test,
            y_prob,
            name="Selected Model",
            ax=ax
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Random Classifier"
        )

        ax.set_title("Customer Churn ROC Curve")

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            self.evaluation_dir / "roc_curve.png",
            dpi=150
        )

        plt.close(fig)

    def log_evaluation(
        self,
        run_id,
        evaluation_report
    ):

        setup_mlflow()

        # Reopen the selected model's training run
        with mlflow.start_run(run_id=run_id):

            # -----------------------------
            # 1. Held-out test metrics
            # -----------------------------

            for name, value in (
                evaluation_report["metrics"].items()
            ):

                mlflow.log_metric(
                    f"test_{name}",
                    float(value)
                )

            # -----------------------------
            # 2. Evaluation configuration
            # -----------------------------

            # Log mutable evaluation settings as metrics
            # because MLflow parameters are immutable.

            mlflow.log_metrics({
                "prediction_threshold": float(
                    evaluation_report[
                        "prediction_threshold"
                    ]
                ),
                "test_samples": float(
                    evaluation_report["test_samples"]
                )
            })

            # -----------------------------
            # 3. Test dataset fingerprint
            # -----------------------------

            mlflow.set_tag(
                "test_data_sha256",
                get_file_hash(self.test_path)
            )

            # -----------------------------
            # 4. Acceptance thresholds
            # -----------------------------

            for name, check in (
                evaluation_report["threshold_checks"].items()
            ):

                mlflow.log_metric(
                    f"required_{name}",
                    float(check["required"])
                )

                mlflow.log_metric(
                    f"passed_{name}",
                    float(check["passed"])
                )

            # -----------------------------
            # 5. Model acceptance status
            # -----------------------------

            mlflow.set_tags({
                "model_status": evaluation_report["status"],
                "model_accepted": str(
                    evaluation_report["accepted"]
                ),
                "pipeline_stage": "model_evaluation"
            })

            # -----------------------------
            # 6. Evaluation artifacts
            # -----------------------------

            mlflow.log_artifacts(
                str(self.evaluation_dir),
                artifact_path="evaluation"
            )

            # -----------------------------
            # 7. Evaluation parameters
            # -----------------------------

            mlflow.log_dict(
                self.params,
                "evaluation/evaluation_config.json"
            )

            logger.info(
                f"Evaluation logged to MLflow run: {run_id}"
            )

    def run(self):

        logger.info("Model evaluation started")

        try:

            self.evaluation_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # -----------------------------
            # Load training report
            # -----------------------------

            with open(
                self.training_metrics_path,
                "r",
                encoding="utf-8"
            ) as file:

                training_report = json.load(file)

            best_candidate = training_report[
                "best_candidate"
            ]

            run_info = training_report[
                "mlflow_runs"
            ][best_candidate]

            run_id = run_info["run_id"]
            model_uri = run_info["model_uri"]

            logger.info(
                f"Evaluating candidate: {best_candidate}"
            )

            # -----------------------------
            # Load selected model
            # -----------------------------

            model_path = (
                self.model_dir
                / f"{best_candidate}.joblib"
            )

            model = joblib.load(model_path)

            # -----------------------------
            # Load held-out test dataset
            # -----------------------------

            df = pd.read_csv(self.test_path)

            X_test = df.drop(columns=["Churn"])
            y_test = df["Churn"]

            # -----------------------------
            # Generate predictions
            # -----------------------------

            y_prob = model.predict_proba(X_test)[:, 1]

            y_pred = (
                y_prob >= self.prediction_threshold
            ).astype(int)

            # -----------------------------
            # Calculate evaluation metrics
            # -----------------------------

            metrics = self.calculate_metrics(
                y_test,
                y_pred,
                y_prob
            )

            # -----------------------------
            # Acceptance checks
            # -----------------------------

            threshold_checks, accepted = (
                self.check_thresholds(metrics)
            )

            status = (
                "ACCEPTED" if accepted else "REJECTED"
            )

            # -----------------------------
            # Classification report
            # -----------------------------

            classification = classification_report(
                y_test,
                y_pred,
                target_names=["No Churn", "Churn"],
                output_dict=True,
                zero_division=0
            )

            self.save_json(
                classification,
                self.evaluation_dir
                / "classification_report.json"
            )

            # -----------------------------
            # Generate evaluation graphs
            # -----------------------------

            self.save_plots(
                y_test,
                y_pred,
                y_prob
            )

            # -----------------------------
            # Complete evaluation report
            # -----------------------------

            evaluation_report = {
                "model_name": best_candidate,
                "model_path": str(
                    model_path.relative_to(PROJECT_ROOT)
                ),
                "mlflow_run_id": run_id,
                "mlflow_model_uri": model_uri,
                "test_samples": len(X_test),
                "prediction_threshold": (
                    self.prediction_threshold
                ),
                "metrics": metrics,
                "threshold_checks": threshold_checks,
                "accepted": accepted,
                "status": status
            }

            self.save_json(
                evaluation_report,
                self.evaluation_dir
                / "evaluation_report.json"
            )

            # -----------------------------
            # Log evaluation to MLflow
            # -----------------------------

            self.log_evaluation(
                run_id=run_id,
                evaluation_report=evaluation_report
            )

            # -----------------------------
            # Final logging
            # -----------------------------

            for name, value in metrics.items():

                logger.info(
                    f"{name}: {value:.4f}"
                )

            if accepted:

                logger.info(
                    "Model ACCEPTED for registration"
                )

            else:

                logger.warning(
                    "Model REJECTED: "
                    "Acceptance thresholds not satisfied"
                )

            logger.info("Model evaluation completed")

            return evaluation_report

        except Exception:

            logger.exception("Model evaluation failed")

            raise


if __name__ == "__main__":

    config = ConfigurationManager()

    evaluation = ModelEvaluation(
        config.get_model_evaluation_config(),
        config.get_model_evaluation_params()
    )

    evaluation.run()
