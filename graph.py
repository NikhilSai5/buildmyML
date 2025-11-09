# graph.py

"""
LangGraph orchestration for the buildmyML pipeline.

Pipeline Steps:
    1. DataLoaderAgent           → Load dataset
    2. PreprocessorAgent         → Clean + preprocess dataset
    3. FeatureEngineeringAgent   → Encode, scale, create features
    4. ModelSelectorAgent        → Use LLM to select best ML models
"""

from langgraph.graph import StateGraph, START, END
from utils.logger import get_logger
from state.pipeline_state import PipelineState

# ✅ Import agents
from agents.data_loader_agent import DataLoaderAgent
from agents.preprocessor_agent import PreprocessorAgent
from agents.feature_agent import FeatureEngineeringAgent
from agents.model_selector_agent import ModelSelectorAgent

logger = get_logger("LangGraph")

# ---------------------------
# ✅ Create Agent Instances
# ---------------------------
loader = DataLoaderAgent()
preprocessor = PreprocessorAgent()
feature_engineer = FeatureEngineeringAgent()
model_selector = ModelSelectorAgent()


# ---------------------------
# ✅ Wrapper Functions (Nodes)
# ---------------------------

def run_data_loader(state: PipelineState) -> PipelineState:
    """Step 1: Load dataset"""
    logger.info("📥 Running DataLoaderAgent...")
    df = loader.load_file(state.dataset_path)
    state.data = df
    logger.info(f"✅ Data loaded → {df.shape}")
    return state


def run_preprocessor(state: PipelineState) -> PipelineState:
    """Step 2: Clean + preprocess"""
    logger.info("🧹 Running PreprocessorAgent...")
    df = preprocessor.preprocess()
    state.data = df
    logger.info("✅ Preprocessing completed")
    return state


def run_feature_engineering(state: PipelineState) -> PipelineState:
    """Step 3: Feature Engineering"""
    logger.info("🔧 Running FeatureEngineeringAgent...")
    df = feature_engineer.feature_engineer()
    state.data = df
    logger.info(f"✅ Feature engineering completed → {df.shape}")
    return state


def run_model_selector(state: PipelineState) -> PipelineState:
    """Step 4: Model Selection via Gemini LLM"""
    logger.info("🤖 Running ModelSelectorAgent...")
    model_plan = model_selector.model_select()
    state.model_plan = model_plan
    logger.info("✅ Model Selection completed")
    return state


# ---------------------------
# ✅ Build Graph Definition
# ---------------------------

def build_graph() -> StateGraph:
    """Build the 4-step LangGraph pipeline"""

    logger.info("⚙️ Building LangGraph pipeline...")

    workflow = StateGraph(PipelineState)

    # ✅ Add nodes for each agent
    workflow.add_node("DataLoaderAgent", run_data_loader)
    workflow.add_node("PreprocessorAgent", run_preprocessor)
    workflow.add_node("FeatureEngineeringAgent", run_feature_engineering)
    workflow.add_node("ModelSelectorAgent", run_model_selector)

    # ✅ Define DAG flow
    workflow.add_edge(START, "DataLoaderAgent")
    workflow.add_edge("DataLoaderAgent", "PreprocessorAgent")
    workflow.add_edge("PreprocessorAgent", "FeatureEngineeringAgent")
    workflow.add_edge("FeatureEngineeringAgent", "ModelSelectorAgent")
    workflow.add_edge("ModelSelectorAgent", END)

    compiled = workflow.compile()

    logger.info("✅ LangGraph pipeline compiled successfully")
    return compiled


# ---------------------------
# ✅ Execute Full Pipeline
# ---------------------------

def run_pipeline_graph(dataset_path: str):
    """Run the full automated pipeline"""
    logger.info(f"🚀 Running pipeline for dataset: {dataset_path}")

    state = PipelineState(dataset_path=dataset_path)

    workflow = build_graph()
    final_state = workflow.invoke(state)

    logger.info("🎉 Pipeline execution complete")
    logger.info(f"✅ Engineered Dataset Shape: {final_state.data.shape}")
    logger.info(f"✅ LLM Model Plan: {final_state.model_plan}")

    return final_state


# Standalone test
if __name__ == "__main__":
    sample = "uploaded_files/sample.csv"
    run_pipeline_graph(sample)
