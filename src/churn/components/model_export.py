import json
import os
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import sklearn

from mlflow.tracking import MlflowClient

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


class ModelExport:

    def __init__(self, config):

        self.model_name = config["registered_model_name"]

        self.model_alias = config["model_alias"]

        self.export_dir = (
            PROJECT_ROOT / config["export_dir"]
        )

    def save_json(self, data, path):

        with open(path, "w", encoding="utf-8") as file:

            json.dump(data, file, indent=4)

    def activate_version(self, version):

        active_path = self.export_dir / "active.json"

        temporary_path = self.export_dir / "active.tmp"

        self.save_json(
            {"active_version": version},
            temporary_path
        )

        os.replace(temporary_path, active_path)

    def run(self):

        logger.info("Model export started")

        try:

            setup_mlflow()

            client = MlflowClient()

            # Resolve champion alias
            model_version = (
                client.get_model_version_by_alias(
                    self.model_name,
                    self.model_alias
                )
            )

            version = str(model_version.version)

            model_uri = (
                f"models:/{self.model_name}/{version}"
            )

            logger.info(
                "Selected model version: %s",
                version
            )

            # Verify acceptance status
            if model_version.tags.get(
                "evaluation_status"
            ) != "ACCEPTED":

                raise ValueError(
                    "Only accepted models can be exported"
                )

            # Retrieve prediction threshold
            threshold = float(
                model_version.tags["prediction_threshold"]
            )

            if not 0 <= threshold <= 1:

                raise ValueError(
                    "Invalid prediction threshold"
                )

            self.export_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            version_dir = (
                self.export_dir / f"v{version}"
            )

            # Reuse an existing verified export
            if version_dir.exists():

                metadata_path = (
                    version_dir / "metadata.json"
                )

                with open(
                    metadata_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    metadata = json.load(file)

                model_path = (
                    version_dir / "pipeline.joblib"
                )

                if (
                    metadata["sha256"]
                    != get_file_hash(model_path)
                ):

                    raise ValueError(
                        "Existing model failed integrity check"
                    )

                if (
                    metadata["model_uri"] != model_uri
                    or metadata["prediction_threshold"]
                    != threshold
                ):

                    raise ValueError(
                        "Existing export metadata differs"
                    )

                joblib.load(model_path)

                self.activate_version(version)

                logger.info(
                    "Existing model version activated"
                )

                return metadata

            # Download complete fitted pipeline
            model = mlflow.sklearn.load_model(
                model_uri
            )

            # Prepare export before activating it
            with tempfile.TemporaryDirectory(
                dir=self.export_dir
            ) as temporary_dir:

                staging_dir = (
                    Path(temporary_dir) / "model"
                )

                staging_dir.mkdir()

                model_path = (
                    staging_dir / "pipeline.joblib"
                )

                joblib.dump(model, model_path)

                # Verify exported model can be loaded
                loaded_model = joblib.load(model_path)

                if not hasattr(
                    loaded_model,
                    "predict_proba"
                ):

                    raise ValueError(
                        "Model does not support predict_proba"
                    )

                metadata = {
                    "model_name": self.model_name,
                    "model_version": version,
                    "model_uri": model_uri,
                    "algorithm": model_version.tags.get(
                        "algorithm", "unknown"
                    ),
                    "prediction_threshold": threshold,
                    "source_run_id": model_version.tags.get(
                        "source_run_id"
                    ),
                    "evaluation_status": "ACCEPTED",
                    "sklearn_version": sklearn.__version__,
                    "sha256": get_file_hash(model_path),
                    "exported_at": datetime.now(
                        timezone.utc
                    ).isoformat()
                }

                self.save_json(
                    metadata,
                    staging_dir / "metadata.json"
                )

                # Publish the complete export
                staging_dir.rename(version_dir)

            # Activate only after successful export
            self.activate_version(version)

            logger.info(
                "Model version %s exported successfully",
                version
            )

            return metadata

        except Exception:

            logger.exception("Model export failed")

            raise


if __name__ == "__main__":

    config = ConfigurationManager()

    exporter = ModelExport(
        config.get_model_export_config()
    )

    exporter.run()
