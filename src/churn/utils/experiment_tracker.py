import os

import mlflow
from dotenv import load_dotenv

from churn.configuration import PROJECT_ROOT
from churn.utils.logger import get_logger
import hashlib
import subprocess
from pathlib import Path

logger = get_logger(__name__)


def setup_mlflow():

    load_dotenv(PROJECT_ROOT / ".env")

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5000"
    )

    experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME",
        "customer-churn-experiments"
    )

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.set_experiment(
        experiment_name
    )

    logger.info(
        "MLflow tracking URI: %s",
        tracking_uri
    )

    return experiment.experiment_id


def get_git_commit():

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True
        ).strip()

    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def get_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def log_artifact_if_exists(file_path, artifact_path=None):

    file_path = Path(file_path)

    if file_path.is_file():

        mlflow.log_artifact(
            str(file_path),
            artifact_path=artifact_path
        )

    else:
        logger.warning(
            "Artifact not found: %s",
            file_path
        )
