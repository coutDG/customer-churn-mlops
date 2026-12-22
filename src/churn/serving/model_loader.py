import hashlib
import json
import logging
import os
from pathlib import Path

import joblib


logger = logging.getLogger(__name__)


class ModelLoader:
    def __init__(self):

        self.model_dir = Path(os.getenv("MODEL_DIR", "deployment/models"))

    @staticmethod
    def calculate_hash(file_path):

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)

        return sha256.hexdigest()

    def load(self):

        logger.info("Loading exported model")

        # Identify active model version
        active_path = self.model_dir / "active.json"

        with open(active_path, "r", encoding="utf-8") as file:
            active = json.load(file)

        version = str(active["active_version"])

        if not version.isdecimal():
            raise ValueError("Invalid model version")

        version_dir = self.model_dir / f"v{version}"

        model_path = version_dir / "pipeline.joblib"

        metadata_path = version_dir / "metadata.json"

        # Load model metadata
        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        # Verify model version
        if str(metadata["model_version"]) != version:
            raise ValueError("Model version mismatch")

        # Verify acceptance status
        if metadata["evaluation_status"] != "ACCEPTED":
            raise ValueError("Model is not accepted")

        # Verify model integrity
        actual_hash = self.calculate_hash(model_path)

        if actual_hash != metadata["sha256"]:
            raise ValueError("Model integrity verification failed")

        # Verify prediction threshold
        threshold = float(metadata["prediction_threshold"])

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid prediction threshold")

        # Load fitted pipeline
        model = joblib.load(model_path)

        if not hasattr(model, "predict_proba"):
            raise ValueError("Invalid classification pipeline")

        logger.info("Model version %s loaded successfully", version)

        return model, metadata
