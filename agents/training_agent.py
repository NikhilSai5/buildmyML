# agents/training_agent.py
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from utils.logger import get_logger
from utils.io import load_yaml, save_yaml
from state.pipeline_state import PipelineState
import os

logger = get_logger("TrainingAgent")

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="llama-3.1-8b-instant")


def model_selection_node(state: PipelineState) -> PipelineState:
    logger.info("🤖 Running Training Agent (model + tuning)...")

    config = load_yaml(state.run_config_path)

    prompt = f"""
    Dataset details and preprocessing plan:
    {config}

    Recommend the best ML model(s) for binary classification (heart disease prediction).
    Also, provide suitable hyperparameter search ranges (YAML format).
    """
    response = llm.invoke(prompt)
    text = response.content

    state.model_plan = {"raw_model_plan": text}
    config["model"] = text
    save_yaml(config, state.run_config_path)

    logger.info("Model selection and hyperparameters added to YAML.")
    return state


graph = StateGraph(PipelineState)
graph.add_node("ModelSelection", model_selection_node)
graph.add_edge(START, "ModelSelection")
graph.add_edge("ModelSelection", END)
compiled_graph = graph.compile()

def run_training_agent(state: PipelineState) -> PipelineState:
    """Run Training Planning stage."""
    return compiled_graph.invoke(state)
