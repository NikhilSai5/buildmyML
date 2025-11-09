# agents/data_loader_agent.py

import pandas as pd
import json
from utils.logger import get_logger
from utils.validators import validate_file_ext, ensure_file_exists

logger = get_logger(__name__)

class DataLoaderAgent:
    """
    Step 1 of AI Pipeline:
    - Accepts file path
    - Validates extension
    - Loads CSV / Excel / JSON files
    - Returns DataFrame
    """

    def load_file(self, file_path: str):
        logger.info(f"⏳ Starting data load process for: {file_path}")

        # Validate file existence
        ensure_file_exists(file_path)

        # Validate file extension
        validate_file_ext(file_path)

        # Load based on extension
        try:
            if file_path.endswith(".csv"):
                df = pd.read_csv(file_path)

            elif file_path.endswith(".json"):
                # JSON → DataFrame
                with open(file_path, "r") as f:
                    data = json.load(f)
                df = pd.json_normalize(data)

            else:
                # Excel (.xlsx / .xls)
                df = pd.read_excel(file_path)

        except Exception as e:
            logger.error(f"❌ Failed to load file: {e}")
            raise ValueError(f"Error reading file: {e}")

        logger.info(f"✅ File loaded successfully — Shape: {df.shape}")
        return df
