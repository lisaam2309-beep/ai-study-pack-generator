"""Streamlit interface for the AI Study Pack Generator workflow."""

from __future__ import annotations

import os

import streamlit as st

from workflow import WorkflowStageError, run_workflow


def get_api_key(user_key: str) -> str:
    """Resolve API key from sidebar, environment, or Streamlit Secrets."""
    key = (user_key or "").strip() or os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        except Exception:
            key = ""
    return key


def main() -> None:
    st.set_page_config(
        page_title="AI Study Pack Generator",
        page_icon="📚",
        layout="wide",
    )
    st.title("📚 AI Study Pack Generator")
    st.write(
        "Create personalized learning materials through a five-stage AI workflow: "
        "planning, content generation, assessment, review, and refinement."
    )

    with st.sidebar:
        st.header("Learner profile")
        learner_name = st.text_input("Name (optional)")
        level = st.selectbox(
