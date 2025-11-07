# utils/io.py
import pandas as pd
import yaml

def load_dataset(path: str) -> pd.DataFrame:
    if path.endswith(".csv"):
        return pd.read_csv(path)
    elif path.endswith(".parquet"):
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")

def save_yaml(obj, path: str):
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)

def load_yaml(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def save_model(model, path: str):
    import joblib
    joblib.dump(model, path)

def load_model(path: str):
    import joblib
    return joblib.load(path)
