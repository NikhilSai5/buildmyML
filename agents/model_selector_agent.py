# agents/model_selector_agent.py

import os
import json
import pandas as pd
from google import genai
from utils.logger import get_logger
from state.pipeline_state import pipeline_state
from dotenv import load_dotenv

# ✅ Load .env
load_dotenv()

logger = get_logger(__name__)

# ✅ Read Gemini API key
GENAI_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GENAI_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in .env")

# ✅ Init Gemini client
client = genai.Client(api_key=GENAI_API_KEY)


class ModelSelectorAgent:
    """Step 4: Model Selection Agent using Gemini 2.5 Flash"""

    def __init__(self):
        pass

    def detect_problem_type(self, df: pd.DataFrame):
        """Rule-based problem type detection."""
        num_unique = df.nunique()
        last_col = df.columns[-1]

        if pd.api.types.is_numeric_dtype(df[last_col]) and num_unique[last_col] > 20:
            return "regression"

        if num_unique[last_col] <= 20:
            return "classification"

        return "unknown"

    def _clean_llm_json(self, text: str) -> str:
        """
        ✅ Removes Markdown fences:
        ```json
        { ... }
        ```
        """
        clean = text.strip()

        # Remove triple-backtick wrappers
        if clean.startswith("```"):
            clean = clean.replace("```json", "")
            clean = clean.replace("```", "")
            clean = clean.strip()

        return clean

    def model_select(self):
        """Main LLM-driven model selection pipeline."""
        df = pipeline_state.data

        if df is None:
            raise ValueError("❌ No engineered dataset found.")

        logger.info("🤖 Starting LLM-based Model Selection...")

        # ✅ Build metadata
        metadata = {
            "num_rows": df.shape[0],
            "num_columns": df.shape[1],
            "columns": list(df.columns),
            "column_types": df.dtypes.astype(str).to_dict(),
            "sample_rows": df.head(3).to_dict(orient="records"),
        }

        problem_guess = self.detect_problem_type(df)
        logger.info(f"🔍 Rule-based guess → {problem_guess}")

        # ✅ Create prompt
        prompt = f"""
You are an expert Machine Learning engineer.

Analyze the dataset metadata and determine the best ML models.

TASKS:
1. Identify the ML problem type.
2. Recommend TOP 3 ML models.
3. Provide hyperparameters.
4. Give reasoning.
5. IMPORTANT: Output VALID JSON ONLY.

--------------- DATASET METADATA ---------------
Rows: {metadata["num_rows"]}
Columns: {metadata["num_columns"]}
Column types: {metadata["column_types"]}
Sample rows: {metadata["sample_rows"]}
Rule-based guess: {problem_guess}
-------------------------------------------------

JSON OUTPUT FORMAT:
{{
    "problem_type": "...",
    "recommended_models": [
        {{
            "name": "...",
            "why": "...",
            "hyperparameters": {{ ... }}
        }}
    ]
}}
"""

        # ✅ Call Gemini LLM
        logger.info("🧠 Sending metadata to Gemini...")
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        raw_text = response.text
        logger.info("✅ Gemini response received.")

        # ✅ Clean LLM output
        cleaned = self._clean_llm_json(raw_text)

        # ✅ Parse safely
        try:
            model_plan = json.loads(cleaned)
        except Exception as e:
            logger.error("❌ Gemini returned invalid JSON.")
            raise ValueError(
                f"Gemini output could not be parsed:\n{cleaned}"
            ) from e

        # ✅ Save output
        os.makedirs("processed_data", exist_ok=True)
        save_path = "processed_data/model_plan.json"

        with open(save_path, "w") as f:
            json.dump(model_plan, f, indent=4)

        logger.info(f"✅ Model plan saved → {save_path}")

        # ✅ Update state
        pipeline_state.model_plan = model_plan

        logger.info("🎉 Model Selection Completed.")
        return model_plan
