# main.py

from fastapi import FastAPI, UploadFile, File, HTTPException
from agents.data_loader_agent import DataLoaderAgent
from agents.preprocessor_agent import PreprocessorAgent
from agents.feature_agent import FeatureEngineeringAgent
from agents.model_selector_agent import ModelSelectorAgent
from utils.io import save_upload_file
from state.pipeline_state import pipeline_state

app = FastAPI(title="buildmyML")

# Initialize agents
data_loader = DataLoaderAgent()
preprocessor = PreprocessorAgent()
feature_engineer = FeatureEngineeringAgent()
model_selector = ModelSelectorAgent()


# ✅ ✅ FULL AUTOMATED PIPELINE
@app.post("/upload")
async def upload_and_run_pipeline(file: UploadFile = File(...)):
    """
    FULL PIPELINE:
    Upload → Load → Preprocess → Feature Engineering → Model Selection
    """
    try:
        # ✅ Step 0: Save file
        file_path = save_upload_file(file.file, file.filename)

        # ✅ Step 1: Data Loading
        df = data_loader.load_file(file_path)
        pipeline_state.data = df

        # ✅ Step 2: Preprocessing
        df = preprocessor.preprocess()
        pipeline_state.data = df

        # ✅ Step 3: Feature Engineering
        df = feature_engineer.feature_engineer()
        pipeline_state.data = df

        # ✅ Step 4: Model Selection (LLM)
        model_plan = model_selector.model_select()
        pipeline_state.model_plan = model_plan

        return {
            "message": "✅ FULL PIPELINE COMPLETED",
            "filename": file.filename,
            "rows": df.shape[0],
            "columns": df.shape[1],
            "model_plan": model_plan,
            "preview": df.head().to_dict(orient="records"),
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ✅ ✅ INDIVIDUAL ENDPOINTS
# ----------------------------------------------


@app.post("/load")
async def load_only(file: UploadFile = File(...)):
    """Run ONLY DataLoaderAgent"""
    try:
        file_path = save_upload_file(file.file, file.filename)
        df = data_loader.load_file(file_path)
        pipeline_state.data = df

        return {
            "message": "✅ Data loaded",
            "shape": df.shape,
            "preview": df.head().to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/preprocess")
async def preprocess_only():
    """Run ONLY PreprocessorAgent"""
    try:
        df = preprocessor.preprocess()
        pipeline_state.data = df

        return {
            "message": "✅ Preprocessing done",
            "shape": df.shape,
            "preview": df.head().to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/features")
async def features_only():
    """Run ONLY FeatureEngineeringAgent"""
    try:
        df = feature_engineer.feature_engineer()
        pipeline_state.data = df

        return {
            "message": "✅ Feature engineering done",
            "shape": df.shape,
            "preview": df.head().to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/model-select")
async def model_select_only():
    """Run ONLY ModelSelectorAgent"""
    try:
        model_plan = model_selector.model_select()
        pipeline_state.model_plan = model_plan

        return {
            "message": "✅ Model selection complete",
            "plan": model_plan
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ✅ ✅ FETCH CURRENT DATA
@app.get("/data-head")
async def data_head():
    """Return first 5 rows of the latest dataset."""
    if pipeline_state.data is None:
        raise HTTPException(status_code=404, detail="No dataset available.")

    df = pipeline_state.data
    return {
        "columns": list(df.columns),
        "preview": df.head().to_dict(orient="records")
    }
