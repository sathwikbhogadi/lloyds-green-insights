"""
LLM insight layer (FR5).

The LLM ONLY explains structured outputs from the ML models and carbon engine.
It never predicts, calculates, or decides eligibility.
"""
from llm.explain import explain  # noqa: F401 — public API

__all__ = ["explain"]
