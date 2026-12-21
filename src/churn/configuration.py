from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigurationManager:

    def __init__(self, config_path=None):

        if config_path is None:
            config_path = PROJECT_ROOT / "configs" / "config.yaml"

        with open(config_path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

    def get_data_ingestion_config(self):
        return self.config["data_ingestion"]

    def get_logging_config(self):
        return self.config["logging"]
    
    def get_data_validation_config(self):
        return self.config["data_validation"]
