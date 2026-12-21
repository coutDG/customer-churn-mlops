import json
import joblib
import pandas as pd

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

    def run(self):

        logger.info("Model training started")

        try:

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

                # Train final pipeline on all training data
                pipeline.fit(X_train, y_train)

                model_path = (
                    self.model_dir / f"{name}.joblib"
                )

                joblib.dump(pipeline, model_path)

                logger.info(
                    f"{name} F1: "
                    f"{metrics['f1']['mean']:.4f}"
                )

                logger.info(
                    f"Model saved to {model_path}"
                )

            selection_metric = self.params["selection_metric"]

            best_model = max(
                results,
                key=lambda name: results[name][
                    selection_metric
                ]["mean"]
            )

            report = {
                "selection_metric": selection_metric,
                "cv_folds": self.params["cv_folds"],
                "models": results,
                "best_candidate": best_model
            }

            with open(
                self.metrics_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(report, file, indent=4)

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
