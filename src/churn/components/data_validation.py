import json

import pandas as pd
import pandera.pandas as pa
import yaml

from churn.configuration import (
    ConfigurationManager,
    PROJECT_ROOT
)
from churn.utils.logger import get_logger


logger = get_logger(__name__)


class DataValidation:

    def __init__(self, config):

        self.input_path = PROJECT_ROOT / config["input_path"]
        self.output_path = PROJECT_ROOT / config["output_path"]
        self.schema_path = PROJECT_ROOT / config["schema_path"]
        self.report_path = PROJECT_ROOT / config["report_path"]

        with open(self.schema_path, "r", encoding="utf-8") as file:
            self.schema_config = yaml.safe_load(file)

    def build_schema(self):

        columns = {}

        dtype_mapping = {
            "str": str,
            "int": int,
            "float": float
        }

        for name, dtype in self.schema_config["columns"].items():

            checks = []

            if name in self.schema_config["non_negative_columns"]:
                checks.append(pa.Check.ge(0))

            if name in self.schema_config["allowed_values"]:
                checks.append(
                    pa.Check.isin(
                        self.schema_config["allowed_values"][name]
                    )
                )

            columns[name] = pa.Column(
                dtype_mapping[dtype],
                checks=checks,
                unique=name in self.schema_config["unique_columns"],
                nullable=(name == "TotalCharges")
            )

        return pa.DataFrameSchema(
            columns,
            strict=True
        )

    def save_report(self, report):

        self.report_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(self.report_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, default=str)

    def run(self):

        logger.info("Data validation started")

        report = {
            "status": "FAILED",
            "errors": []
        }

        try:

            df = pd.read_csv(self.input_path)

            report["rows"] = len(df)
            report["columns"] = len(df.columns)

            # Convert known blank strings into missing values
            df["TotalCharges"] = (
                df["TotalCharges"]
                .replace(r"^\s*$", float("nan"), regex=True)
            )

            # Reject unexpected non-numeric values
            df["TotalCharges"] = pd.to_numeric(
                df["TotalCharges"],
                errors="raise"
            ).astype(float)

            schema = self.build_schema()

            validated_df = schema.validate(
                df,
                lazy=True
            )

            self.output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            validated_df.to_csv(
                self.output_path,
                index=False
            )

            report["status"] = "PASSED"
            report["missing_total_charges"] = int(
                validated_df["TotalCharges"].isna().sum()
            )

            logger.info("Data validation completed successfully")

            return self.output_path

        except pa.errors.SchemaErrors as error:

            report["errors"] = error.failure_cases.to_dict(
                orient="records"
            )

            logger.exception("Schema validation failed")

            raise

        except Exception as error:

            report["errors"] = [str(error)]

            logger.exception("Data validation failed")

            raise

        finally:

            self.save_report(report)


if __name__ == "__main__":

    config = ConfigurationManager()

    validation = DataValidation(
        config.get_data_validation_config()
    )

    validation.run()
