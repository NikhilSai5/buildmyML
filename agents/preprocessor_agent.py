# agents/preprocessor_agent.py

import os
import pandas as pd
from utils.logger import get_logger
from state.pipeline_state import pipeline_state

logger = get_logger(__name__)


class PreprocessorAgent:
    """
    Step 2: Data Preprocessing Agent
    - Handle missing values
    - Remove duplicates
    - Fix incorrect datatypes
    - Normalize text columns
    - Drop unnecessary columns
    """

    def __init__(self):
        pass

    def preprocess(
        self,
        drop_columns: list = None,
        text_normalize: bool = True
    ):
        """Perform preprocessing on the currently loaded dataframe."""

        df = pipeline_state.data

        if df is None:
            raise ValueError("No dataset loaded. Upload a file first.")

        logger.info("🔧 Starting preprocessing step...")

        # -------------------------------------
        # ✅ 1. Drop unused columns (optional)
        # -------------------------------------
        if drop_columns:
            logger.info(f"🗑️ Dropping columns: {drop_columns}")
            df = df.drop(columns=drop_columns, errors="ignore")

        # -------------------------------------
        # ✅ 2. Remove duplicates
        # -------------------------------------
        before = df.shape[0]
        df = df.drop_duplicates()
        after = df.shape[0]
        logger.info(f"✅ Removed {before - after} duplicate rows")

        # -------------------------------------
        # ✅ 3. Handle missing values
        # -------------------------------------
        for col in df.columns:
            if df[col].dtype in ["int64", "float64"]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "unknown")

        logger.info("✅ Missing values handled")

        # -------------------------------------
        # ✅ 4. Fix incorrect datatypes
        # -------------------------------------
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
                continue
            except:
                pass

            try:
                df[col] = pd.to_datetime(df[col])
                continue
            except:
                pass

        logger.info("✅ Datatype correction completed")

        # -------------------------------------
        # ✅ 5. Normalize text columns
        # -------------------------------------
        if text_normalize:
            for col in df.columns:
                if df[col].dtype == object:
                    df[col] = df[col].astype(str).str.lower().str.strip()

            logger.info("✅ Text normalization applied")

        # ✅ Ensure processed_data dir exists
        os.makedirs("processed_data", exist_ok=True)

        # ✅ Save cleaned dataset
        save_path = "processed_data/cleaned_dataset.csv"
        df.to_csv(save_path, index=False)

        logger.info(f"✅ Cleaned dataset saved to: {save_path}")

        # ✅ Update global pipeline state
        pipeline_state.data = df

        logger.info("🎉 Preprocessing completed successfully.")
        return df
