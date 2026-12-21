import shutil
from pathlib import Path

from churn.configuration import (
    ConfigurationManager,
    PROJECT_ROOT
)

from churn.utils.logger import get_logger


logger = get_logger(__name__)


class DataIngestion:

    def __init__(self, config):

        self.source_path = PROJECT_ROOT / config["source_path"]

        self.output_dir = PROJECT_ROOT / config["output_dir"]

        self.output_path = (
            self.output_dir / config["output_filename"]
        )

    def run(self):

        logger.info("Data ingestion started")

        try:

            if not self.source_path.is_file():
                raise FileNotFoundError(
                    f"Dataset not found: {self.source_path}"
                )

            self.output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy2(
                self.source_path,
                self.output_path
            )

            logger.info(
                f"Dataset saved to {self.output_path}"
            )

            logger.info("Data ingestion completed")

            return self.output_path

        except Exception:

            logger.exception("Data ingestion failed")

            raise


if __name__ == "__main__":

    config = ConfigurationManager()

    ingestion = DataIngestion(
        config.get_data_ingestion_config()
    )

    ingestion.run()
