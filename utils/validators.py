# utils/validators.py
from utils.io import load_yaml
from utils.logger import get_logger

logger = get_logger("Validator")

def validate_config(config_path="configs/current_run.yaml", schema_path="configs/schema.yaml"):
    config = load_yaml(config_path)
    schema = load_yaml(schema_path)

    def validate_dict(config_node, schema_node, path="root"):
        if isinstance(schema_node, dict):
            if not isinstance(config_node, dict):
                raise ValueError(f"{path} should be a dict")

            for key, sub_schema in schema_node.items():
                if key not in config_node:
                    raise ValueError(f"Missing required field: {path}.{key}")

                validate_dict(config_node[key], sub_schema, f"{path}.{key}")

        elif isinstance(schema_node, list):
            if config_node not in schema_node:
                raise ValueError(f"{path} must be one of {schema_node}, got {config_node}")

        elif schema_node == "string" and not isinstance(config_node, str):
            raise ValueError(f"{path} must be a string")

        elif schema_node == "boolean" and not isinstance(config_node, bool):
            raise ValueError(f"{path} must be a boolean")

        elif schema_node == "int" and not isinstance(config_node, int):
            raise ValueError(f"{path} must be an integer")

        elif schema_node == "float" and not isinstance(config_node, float):
            raise ValueError(f"{path} must be a float")

    logger.info("Validating current_run.yaml against schema.yaml...")
    validate_dict(config, schema)
    logger.info("✅ Config validation passed.")
