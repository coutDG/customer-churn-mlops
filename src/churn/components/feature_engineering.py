import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from churn.configuration import (
    ConfigurationManager,
    PROJECT_ROOT
)

from churn.utils.logger import get_logger


logger = get_logger(__name__)


class FeatureEngineering:

    def __init__(self, config, params):

        self.input_path = PROJECT_ROOT / config["input_path"]
        self.train_path = PROJECT_ROOT / config["train_path"]
        self.test_path = PROJECT_ROOT / config["test_path"]

        self.preprocessor_path = (
            PROJECT_ROOT / config["preprocessor_path"]
        )

        self.metadata_path = (
            PROJECT_ROOT / config["metadata_path"]
        )

        self.params = params

    def build_preprocessor(self, X):

        numerical_features = self.params["numerical_features"]

        binary_features = self.params["binary_features"]

        categorical_features = [
            column for column in X.columns
            if column not in numerical_features
            and column not in binary_features
        ]

        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ])

        preprocessor = ColumnTransformer([
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            ),
            (
                "binary",
                "passthrough",
                binary_features
            )
        ])

        return preprocessor

    def run(self):

        logger.info("Feature engineering started")

        try:

            df = pd.read_csv(self.input_path)

            df = df.drop(
                columns=self.params["drop_columns"]
            )

            target = self.params["target_column"]

            df[target] = df[target].map({
                "Yes": 1,
                "No": 0
            })

            if df[target].isna().any():
                raise ValueError("Invalid target values detected")

            X = df.drop(columns=[target])
            y = df[target]

            logger.info("Splitting dataset")

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.params["test_size"],
                random_state=self.params["random_state"],
                stratify=y
            )

            logger.info("Building preprocessing pipeline")

            preprocessor = self.build_preprocessor(X_train)

            # Create output directories
            for path in [
                self.train_path,
                self.test_path,
                self.preprocessor_path,
                self.metadata_path
            ]:
                path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

            # Save the training and testing datasets
            train_df = X_train.copy()
            train_df[target] = y_train

            test_df = X_test.copy()
            test_df[target] = y_test

            train_df.to_csv(self.train_path, index=False)
            test_df.to_csv(self.test_path, index=False)

            # Save the unfitted preprocessing pipeline
            joblib.dump(
                preprocessor,
                self.preprocessor_path
            )

            metadata = {
                "total_rows": len(df),
                "training_rows": len(X_train),
                "testing_rows": len(X_test),
                "input_features": X.columns.tolist(),
                "feature_count": len(X.columns),
                "target_column": target,
                "test_size": self.params["test_size"],
                "random_state": self.params["random_state"],
                "training_churn_rate": float(y_train.mean()),
                "testing_churn_rate": float(y_test.mean())
            }

            with open(
                self.metadata_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(metadata, file, indent=4)

            logger.info(
                f"Training rows: {len(X_train)}"
            )

            logger.info(
                f"Testing rows: {len(X_test)}"
            )

            logger.info("Feature engineering completed")

        except Exception:

            logger.exception("Feature engineering failed")

            raise


if __name__ == "__main__":

    config = ConfigurationManager()

    feature_engineering = FeatureEngineering(
        config.get_feature_engineering_config(),
        config.get_feature_engineering_params()
    )

    feature_engineering.run()
