# agents/data_agent.py
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from utils.logger import get_logger
from utils.io import save_yaml
from state.pipeline_state import PipelineState
import os

logger = get_logger("DataAgent")


load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="llama-3.1-8b-instant")


def decide_data_plan_node(state: PipelineState) -> PipelineState:
    logger.info("🧹 Running Data Agent (cleaning + features)...")

    prompt = f"""
    The EDA summary is:
    {state.eda_summary}

    Suggest:
    1. Data cleaning steps (imputation, outlier handling, columns to drop)
    2. Feature transformations (encoding, scaling, selection)
    Output valid YAML under keys: cleaning, features.
    """
    response = llm.invoke(prompt)
    reply_text = response.content

    # Save raw plan for now
    state.cleaning_plan = {"raw_plan": reply_text}
    state.feature_plan = {"raw_plan": reply_text}

    save_yaml({
        "data": {"path": state.dataset_path, "target": "target"},
        "cleaning": state.cleaning_plan,
        "features": state.feature_plan,
    }, state.run_config_path)

    logger.info("Cleaning and feature plans saved to YAML.")
    return state


graph = StateGraph(PipelineState)
graph.add_node("DecideDataPlan", decide_data_plan_node)
graph.add_edge(START, "DecideDataPlan")
graph.add_edge("DecideDataPlan", END)
compiled_graph = graph.compile()

def run_data_agent(state: PipelineState) -> PipelineState:
    """Run Data Planning stage."""
    return compiled_graph.invoke(state)
