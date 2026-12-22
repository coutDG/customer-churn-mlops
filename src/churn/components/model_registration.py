
import json

import mlflow

from mlflow.tracking import MlflowClient

from churn.configuration import (
    ConfigurationManager,
    PROJECT_ROOT
)

from churn.utils.logger import get_logger

from churn.utils.experiment_tracker import setup_mlflow


logger = get_logger(__name__)


class ModelRegistration:

    def __init__(self, config):

        self.evaluation_report_path = (
            PROJECT_ROOT / config["evaluation_report_path"]
        )

        self.registration_report_path = (
            PROJECT_ROOT / config["registration_report_path"]
        )

        self.registered_model_name = (
            config["registered_model_name"]
        )

        self.candidate_alias = config["candidate_alias"]

        self.champion_alias = config["champion_alias"]

    def save_report(self, report):

        self.registration_report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            self.registration_report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(report, file, indent=4)

    def run(self):

        logger.info("Model registration started")

        try:

            # Load evaluation results
            with open(
                self.evaluation_report_path,
                "r",
                encoding="utf-8"
            ) as file:

                evaluation = json.load(file)

            # Acceptance gate
            if not evaluation["accepted"]:

                logger.warning(
                    "Model rejected. Registration skipped."
                )

                report = {
                    "registered": False,
                    "status": "REJECTED",
                    "model_name": evaluation["model_name"],
                    "reason": "Acceptance thresholds not met"
                }

                self.save_report(report)

                return report

            # Connect to MLflow
            setup_mlflow()

            client = MlflowClient()

            model_uri = evaluation["mlflow_model_uri"]

            run_id = evaluation["mlflow_run_id"]

            # Register the accepted model
            model_version = mlflow.register_model(
                model_uri=model_uri,
                name=self.registered_model_name
            )

            version = model_version.version

            # Assign candidate alias
            client.set_registered_model_alias(
                name=self.registered_model_name,
                alias=self.candidate_alias,
                version=version
            )

            # Add model version metadata
            tags = {
                "algorithm": evaluation["model_name"],
                "source_run_id": run_id,
                "evaluation_status": evaluation["status"],
                "prediction_threshold": str(
                    evaluation["prediction_threshold"]
                )
            }

            for name, value in evaluation["metrics"].items():

                tags[f"test_{name}"] = str(value)

            for key, value in tags.items():

                client.set_model_version_tag(
                    name=self.registered_model_name,
                    version=version,
                    key=key,
                    value=value
                )

            # Add description
            client.update_model_version(
                name=self.registered_model_name,
                version=version,
                description=(
                    f"Accepted customer churn model. "
                    f"Algorithm: {evaluation['model_name']}. "
                    f"Source run: {run_id}."
                )
            )

            # Save registration report
            report = {
                "registered": True,
                "status": "REGISTERED",
                "registered_model_name": (
                    self.registered_model_name
                ),
                "algorithm": evaluation["model_name"],
                "version": str(version),
                "alias": self.candidate_alias,
                "run_id": run_id,
                "source_model_uri": model_uri,
                "registered_model_uri": (
                    f"models:/{self.registered_model_name}"
                    f"/{version}"
                ),
                "prediction_threshold": (
                    evaluation["prediction_threshold"]
                ),
                "metrics": evaluation["metrics"]
            }

            self.save_report(report)

            logger.info(
                "Registered model: %s, version: %s",
                self.registered_model_name,
                version
            )

            logger.info("Model registration completed")

            return report

        except Exception:

            logger.exception("Model registration failed")

            raise


if __name__ == "__main__":

    config = ConfigurationManager()

    registration = ModelRegistration(
        config.get_model_registration_config()
    )

    registration.run()
