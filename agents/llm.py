# agents/llm.py
"""
LLM Initialization for all agents.

This module centralizes the creation of the Groq client and default settings.
All agents should import `get_llm_client()` and `DEFAULT_MODEL` from here.
"""

import os
from groq import Groq
from utils.logger import get_logger

logger = get_logger("LLM")

# Default model name — change as needed
DEFAULT_MODEL = "mixtral-8x7b"   # or "llama-3-70b", "gemma-7b", etc.

_client = None  # internal singleton


def get_llm_client():
    """
    Returns a singleton Groq LLM client instance.
    Initializes it lazily (on first call).
    """
    global _client
    if _client is not None:
        return _client

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        logger.error("❌ GROQ_API_KEY not found. Set it as an environment variable.")
        return None

    try:
        _client = Groq(api_key=api_key)
        logger.info(f"✅ Groq client initialized successfully with model '{DEFAULT_MODEL}'.")
        return _client
    except Exception as e:
        logger.error(f"Failed to initialize Groq client: {e}")
        return None


def query_llm(prompt: str, system_message: str = "You are a data science assistant.", temperature: float = 0.4) -> str:
    """
    Wrapper function to send a prompt to the Groq LLM and return its text output.
    Handles errors and consistent model usage across all agents.
    """
    client = get_llm_client()
    if client is None:
        raise RuntimeError("Groq client not initialized. Cannot query LLM.")

    try:
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Error during LLM query: {e}")
        return ""
