import logging
from pathlib import Path

from churn.configuration import (
    ConfigurationManager,
    PROJECT_ROOT
)


config = ConfigurationManager().get_logging_config()

log_dir = PROJECT_ROOT / config["log_dir"]

log_dir.mkdir(parents=True, exist_ok=True)


logging.basicConfig(
    level=config["level"],
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(
            log_dir / "pipeline.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)


def get_logger(name):
    return logging.getLogger(name)
