# utils/validators.py

import os

def ensure_file_exists(filepath: str):
    """Ensure uploaded file exists on disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")


def validate_file_ext(filepath: str):
    """Validate allowed file extensions."""
    allowed = [".csv", ".xlsx", ".xls", ".json"]
    if not any(filepath.endswith(ext) for ext in allowed):
        raise ValueError(
            "Unsupported file format. Allowed: CSV, Excel (.xlsx/.xls), JSON."
        )
