import hashlib
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier


def main():

    root = Path(os.environ["CI_MODEL_DIR"])

    version_dir = root / "v1"

    version_dir.mkdir(parents=True, exist_ok=True)

    X = pd.DataFrame({"tenure": [1, 2, 3, 4]})

    y = [0, 1, 0, 1]

    model = DummyClassifier(strategy="constant", constant=1)

    model.fit(X, y)

    model_path = version_dir / "pipeline.joblib"

    joblib.dump(model, model_path)

    checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()

    metadata = {
        "model_name": "ci-test-model",
        "model_version": "1",
        "algorithm": "dummy_classifier",
        "prediction_threshold": 0.5,
        "evaluation_status": "ACCEPTED",
        "sha256": checksum,
    }

    (version_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    (root / "active.json").write_text(
        json.dumps({"active_version": "1"}), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
