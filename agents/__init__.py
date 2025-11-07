# agents/__init__.py
"""
Agents Package

Each agent uses a shared Groq LLM client to make reasoning or decision calls.

Agents:
- analysis_agent: performs dataset understanding and EDA
- data_agent: decides cleaning and feature engineering steps
- training_agent: chooses model algorithms and hyperparameters
- evaluation_agent: evaluates model results and ensures honesty
"""
