# agents/analysis_agent.py
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from utils.logger import get_logger
from utils.io import load_dataset
from state.pipeline_state import PipelineState
import os

logger = get_logger("AnalysisAgent")


load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="llama-3.1-8b-instant")


def perform_eda_node(state: PipelineState) -> PipelineState:
    logger.info("🔍 Running EDA Agent...")
    df = load_dataset(state.dataset_path)

    basic_stats = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": df.isna().sum().to_dict(),
        "numeric_columns": df.select_dtypes(include='number').columns.tolist(),
        "categorical_columns": df.select_dtypes(exclude='number').columns.tolist()
    }

    prompt = f"""
    You are a data analyst. Here's the dataset summary:
    {basic_stats}
    Provide short insights about data quality, balance, and potential issues.
    """
    response = llm.invoke(prompt)
    state.eda_summary = {"stats": basic_stats, "llm_insight": response.content}

    logger.info("EDA summary added to pipeline state.")
    return state


graph = StateGraph(PipelineState)
graph.add_node("PerformEDA", perform_eda_node)
graph.add_edge(START, "PerformEDA")
graph.add_edge("PerformEDA", END)
compiled_graph = graph.compile()

def run_analysis_agent(state: PipelineState) -> PipelineState:
    """Run EDA stage."""
    return compiled_graph.invoke(state)
