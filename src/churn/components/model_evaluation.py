import json
import joblib
import pandas as pd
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


logger = get_logger(__name__)


class ModelEvaluation:

    def __init__(self, config, params):

        self.test_path = PROJECT_ROOT / config["test_path"]

        self.model_dir = PROJECT_ROOT / config["model_dir"]

        self.training_metrics_path = (
            PROJECT_ROOT / config["training_metrics_path"]
        )

        self.evaluation_dir = (
            PROJECT_ROOT / config["evaluation_dir"]
        )

        self.params = params

        self.evaluation_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def save_json(self, data, filename):

        path = self.evaluation_dir / filename

        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

    def calculate_metrics(self, y_true, y_pred, y_prob):

        return {
            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),
            "precision": float(
                precision_score(
                    y_true, y_pred, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_true, y_pred, zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y_true, y_pred, zero_division=0
                )
            ),
            "roc_auc": float(
                roc_auc_score(y_true, y_prob)
            )
        }

    def check_thresholds(self, metrics):

        thresholds = self.params["thresholds"]

        checks = {}

        for metric, minimum in thresholds.items():

            checks[metric] = {
                "actual": metrics[metric],
                "required": minimum,
                "passed": metrics[metric] >= minimum
            }

        accepted = all(
            check["passed"]
            for check in checks.values()
        )

        return accepted, checks

    def save_plots(self, y_true, y_pred, y_prob):

        # Confusion matrix
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            labels=[0, 1],
            display_labels=["No Churn", "Churn"],
            cmap="Blues"
        )

        plt.title("Customer Churn Confusion Matrix")
        plt.tight_layout()

        plt.savefig(
            self.evaluation_dir / "confusion_matrix.png",
            dpi=150
        )

        plt.close()

        # ROC curve
        RocCurveDisplay.from_predictions(
            y_true,
            y_prob
        )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray"
        )

        plt.title("Receiver Operating Characteristic")
        plt.tight_layout()

        plt.savefig(
            self.evaluation_dir / "roc_curve.png",
            dpi=150
        )

        plt.close()

    def run(self):

        logger.info("Model evaluation started")

        try:

            # Identify the best candidate
            with open(
                self.training_metrics_path,
                "r",
                encoding="utf-8"
            ) as file:

                training_report = json.load(file)

            best_model = training_report["best_candidate"]

            logger.info(
                f"Evaluating candidate: {best_model}"
            )

            # Load trained pipeline
            model_path = (
                self.model_dir / f"{best_model}.joblib"
            )

            model = joblib.load(model_path)

            # Load unseen test dataset
            df = pd.read_csv(self.test_path)

            X_test = df.drop(columns=["Churn"])
            y_test = df["Churn"]

            # Generate predictions
            threshold = self.params["prediction_threshold"]

            y_prob = model.predict_proba(X_test)[:, 1]

            y_pred = (y_prob >= threshold).astype(int)

            # Calculate evaluation metrics
            metrics = self.calculate_metrics(
                y_test,
                y_pred,
                y_prob
            )

            # Check production acceptance requirements
            accepted, checks = self.check_thresholds(
                metrics
            )

            # Generate classification report
            detailed_report = classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=["No Churn", "Churn"],
                output_dict=True,
                zero_division=0
            )

            self.save_json(
                detailed_report,
                "classification_report.json"
            )

            # Generate visual artifacts
            self.save_plots(
                y_test,
                y_pred,
                y_prob
            )

            # Generate final evaluation report
            report = {
                "model_name": best_model,
                "test_samples": len(X_test),
                "prediction_threshold": threshold,
                "metrics": metrics,
                "threshold_checks": checks,
                "accepted": accepted,
                "status": (
                    "ACCEPTED" if accepted else "REJECTED"
                )
            }

            self.save_json(
                report,
                "evaluation_report.json"
            )

            for metric, value in metrics.items():

                logger.info(
                    f"{metric}: {value:.4f}"
                )

            if accepted:

                logger.info(
                    "Model passed all acceptance thresholds"
                )

            else:

                logger.warning(
                    "Model failed acceptance thresholds"
                )

            logger.info("Model evaluation completed")

            return report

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
