# agents/evaluation_agent.py
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from utils.logger import get_logger
from state.pipeline_state import PipelineState
import os

logger = get_logger("EvaluationAgent")

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="llama-3.1-8b-instant")


def evaluate_model_node(state: PipelineState) -> PipelineState:
    logger.info("📊 Running Evaluation Agent...")

    prompt = f"""
    Here are the model evaluation metrics:
    {state.evaluation_report}

    Provide:
    - A brief performance assessment (good / overfitting / weak)
    - Possible improvements
    - Whether retraining is necessary
    """
    response = llm.invoke(prompt)
    text = response.content

    state.evaluation_report["llm_feedback"] = text
    logger.info("Evaluation feedback added to pipeline state.")
    return state


graph = StateGraph(PipelineState)
graph.add_node("EvaluateModel", evaluate_model_node)
graph.add_edge(START, "EvaluateModel")
graph.add_edge("EvaluateModel", END)
compiled_graph = graph.compile()

def run_evaluation_agent(state: PipelineState) -> PipelineState:
    """Run Evaluation stage."""
    return compiled_graph.invoke(state)
