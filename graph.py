# graph.py
"""
LangGraph orchestration for the AutoML pipeline builder.

This graph connects all individual agents in sequence:
    1. analysis_agent       → EDA summary
    2. data_agent           → Cleaning + feature plan
    3. training_agent       → Model + hyperparameters
    4. evaluation_agent     → Honest model evaluation
"""

from langgraph.graph import StateGraph, START, END
from state.pipeline_state import PipelineState
from utils.logger import get_logger

# Import all agents
from agents.analysis_agent import run_analysis_agent
from agents.data_agent import run_data_agent
from agents.training_agent import run_training_agent
from agents.evaluation_agent import run_evaluation_agent


# Initialize logger
logger = get_logger("LangGraph")


# Define graph function
def build_graph() -> StateGraph:
    """
    Builds and compiles the LangGraph pipeline graph.
    """
    logger.info("⚙️ Building LangGraph pipeline...")
    workflow = StateGraph(PipelineState)

    # Add agent nodes
    workflow.add_node("AnalysisAgent", run_analysis_agent)
    workflow.add_node("DataAgent", run_data_agent)
    workflow.add_node("TrainingAgent", run_training_agent)
    workflow.add_node("EvaluationAgent", run_evaluation_agent)

    # Define flow: START → Analysis → Data → Training → Evaluation → END
    workflow.add_edge(START, "AnalysisAgent")
    workflow.add_edge("AnalysisAgent", "DataAgent")
    workflow.add_edge("DataAgent", "TrainingAgent")
    workflow.add_edge("TrainingAgent", "EvaluationAgent")
    workflow.add_edge("EvaluationAgent", END)

    # Compile final executable graph
    compiled_graph = workflow.compile()
    logger.info("✅ LangGraph pipeline compiled successfully.")
    return compiled_graph


def run_pipeline_graph(dataset_path: str):
    """
    Executes the full pipeline graph sequentially.
    Called from main.py or CLI.
    """
    logger.info(f"🚀 Starting AutoML pipeline for dataset: {dataset_path}")

    # Initialize pipeline state
    state = PipelineState(dataset_path=dataset_path)

    # Build and execute graph
    workflow = build_graph()
    final_state = workflow.invoke(state)

    logger.info("🎯 Pipeline execution complete.")
    logger.info(f"EDA Summary Keys: {list(final_state.eda_summary.keys())}")
    logger.info(f"Cleaning Plan: {bool(final_state.cleaning_plan)}")
    logger.info(f"Model Plan: {bool(final_state.model_plan)}")
    logger.info(f"Evaluation Report: {bool(final_state.evaluation_report)}")

    return final_state


# Optional: run standalone for quick test
if __name__ == "__main__":
    sample_path = "data/raw/heart.csv"
    if not sample_path:
        logger.error("Dataset path not provided.")
    else:
        run_pipeline_graph(sample_path)
