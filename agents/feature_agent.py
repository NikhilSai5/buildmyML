# agents/feature_agent.py

import os
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from utils.logger import get_logger
from state.pipeline_state import pipeline_state

logger = get_logger(__name__)


class FeatureEngineeringAgent:
    """
    Step 3: Feature Engineering Agent
    - Encode categorical columns (OneHotEncoder)
    - Scale numerical columns (StandardScaler)
    - Create new auto features (length, word count, etc.)
    - Select important features using ExtraTrees
    """

    def __init__(self):
        pass

    def feature_engineer(self, target_column: str | None = None):
        """
        Perform feature engineering on the preprocessed dataframe.
        """
        df = pipeline_state.data

        if df is None:
            raise ValueError("No data available. Run preprocessing first.")

        logger.info("🧪 Starting Feature Engineering step...")

        # -------------------------------
        # ✅ 1. Auto new feature creation
        # -------------------------------
        df = self._create_auto_features(df)

        # -------------------------------
        # ✅ 2. Identify column types
        # -------------------------------
        num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

        if target_column and target_column in num_cols:
            num_cols.remove(target_column)

        logger.info(f"🔢 Numeric columns: {num_cols}")
        logger.info(f"🔤 Categorical columns: {cat_cols}")

        # -------------------------------
        # ✅ 3. Build ColumnTransformer
        # -------------------------------
        transformer = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ],
            remainder="drop"
        )

        pipeline = Pipeline(steps=[("transform", transformer)])
        X_transformed = pipeline.fit_transform(df)

        feature_names = (
            pipeline.named_steps["transform"]
            .get_feature_names_out()
        )

        # ✅ Always safe (works for dense / sparse)
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()   # convert sparse → dense

        df_transformed = pd.DataFrame(X_transformed, columns=feature_names)



        # -------------------------------
        # ✅ 4. Feature importance selection
        # -------------------------------
        if target_column and target_column in df.columns:
            y = df[target_column].values

            try:
                model = ExtraTreesClassifier() if df[target_column].dtype in ["object"] else ExtraTreesRegressor()
                model.fit(df_transformed, y)

                importances = model.feature_importances_
                importance_df = pd.DataFrame({
                    "feature": feature_names,
                    "importance": importances
                }).sort_values("importance", ascending=False)

                top_features = importance_df.head(30)["feature"].tolist()
                df_transformed = df_transformed[top_features]

                logger.info("🏆 Selected top important features.")
            except Exception as e:
                logger.warning(f"⚠️ Feature selection skipped: {e}")

        # -------------------------------
        # ✅ Save engineered dataset
        # -------------------------------
        os.makedirs("processed_data", exist_ok=True)
        save_path = "processed_data/engineered_dataset.csv"
        df_transformed.to_csv(save_path, index=False)

        logger.info(f"✅ Engineered dataset saved to: {save_path}")

        # -------------------------------
        # ✅ Update pipeline state
        # -------------------------------
        pipeline_state.data = df_transformed

        logger.info("🎉 Feature Engineering completed.")
        return df_transformed

    # -----------------------------------------------------------------
    # ✅ Helper: Auto Feature Creation
    # -----------------------------------------------------------------
    def _create_auto_features(self, df):
        logger.info("✨ Auto-generating features...")

        for col in df.columns:
            if df[col].dtype == object:
                df[f"{col}_charlen"] = df[col].astype(str).apply(len)
                df[f"{col}_wordcount"] = df[col].astype(str).apply(lambda x: len(x.split()))

        logger.info("✅ Auto features created.")
        return df
