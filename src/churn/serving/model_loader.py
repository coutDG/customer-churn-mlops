
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

from churn.utils.logger import get_logger
from churn.utils.experiment_tracker import setup_mlflow


logger = get_logger(__name__)


class ModelLoader:

    def __init__(self, config):

        self.model_name = config["registered_model_name"]

        self.model_alias = config["model_alias"]

    def load(self):

        logger.info("Loading registered model")

        setup_mlflow()

        client = MlflowClient()

        # Resolve champion alias
        model_version = client.get_model_version_by_alias(
            self.model_name,
            self.model_alias
        )

        version = str(model_version.version)

        # Pin the exact model version
        model_uri = (
            f"models:/{self.model_name}/{version}"
        )

        # Retrieve the evaluated prediction threshold
        threshold = float(
            model_version.tags["prediction_threshold"]
        )

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Invalid prediction threshold"
            )

        # Load complete fitted pipeline
        model = mlflow.sklearn.load_model(model_uri)

        metadata = {
            "model_name": self.model_name,
            "model_version": version,
            "model_alias": self.model_alias,
            "model_uri": model_uri,
            "algorithm": model_version.tags.get(
                "algorithm",
                "unknown"
            ),
            "prediction_threshold": threshold
        }

        logger.info(
            "Loaded model version %s",
            version
        )

        return model, metadata
