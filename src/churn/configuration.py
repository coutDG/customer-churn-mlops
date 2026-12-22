from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigurationManager:

    def __init__(self, config_path=None, params_path=None):

        if config_path is None:
            config_path = PROJECT_ROOT / "configs" / "config.yaml"

        if params_path is None:
            params_path = PROJECT_ROOT / "params.yaml"

        with open(config_path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        with open(params_path, "r", encoding="utf-8") as file:
            self.params = yaml.safe_load(file)

    def get_data_ingestion_config(self):
        return self.config["data_ingestion"]

    def get_logging_config(self):
        return self.config["logging"]

    def get_data_validation_config(self):
        return self.config["data_validation"]

    def get_feature_engineering_config(self):
        return self.config["feature_engineering"]

    def get_feature_engineering_params(self):
        return self.params["feature_engineering"]

    def get_model_training_config(self):
        return self.config["model_training"]

    def get_model_training_params(self):
        return self.params["model_training"]
    
    def get_model_evaluation_config(self):
        return self.config["model_evaluation"]

    def get_model_evaluation_params(self):
        return self.params["model_evaluation"]
    
    def get_model_registration_config(self):

        return self.config["model_registration"]
    
    def get_model_serving_config(self):

        return self.config["model_serving"]
    def get_model_export_config(self):

        return self.config["model_export"]
