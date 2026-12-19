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
            "Current learning level",
            ["Middle school", "High school", "College / University",
             "Beginner adult learner", "Advanced"],
            index=1,
        )
        prior_knowledge = st.selectbox(
            "Current knowledge",
            ["Beginner — new to this topic", "Some knowledge",
             "Confident — need deeper practice"],
        )
        learning_goal = st.text_area(
            "Learning goal",
            placeholder="e.g. Understand the topic and prepare for an assessment.",
        )
        available_time = st.selectbox(
            "Available study time",
            ["30 minutes", "1 hour", "2 hours", "3 hours", "5+ hours"],
            index=2,
        )
        language = st.selectbox(
            "Output language",
            ["English", "Urdu", "Arabic", "Spanish", "French"],
        )
        api_key_input = st.text_input(
            "Groq API key",
            type="password",
            help="Alternatively, set GROQ_API_KEY in Streamlit Secrets.",
        )

    left, right = st.columns(2)

    with left:
        st.subheader("Study topic")
        subject = st.text_input("Subject", placeholder="e.g. Biology")
        topic = st.text_area(
            "Topic or chapter",
            placeholder="e.g. Homeostasis: kidney function and osmoregulation",
            height=100,
        )
        curriculum = st.text_input(
            "Exam board / curriculum (optional)",
            placeholder="e.g. AKUEB, Cambridge, CBSE",
        )
        syllabus_notes = st.text_area(
            "Syllabus points or teacher instructions (optional)",
            height=100,
        )

    with right:
        st.subheader("Study-pack settings")
        mcq_count = st.slider("Number of MCQs", 0, 25, 8)
        short_count = st.slider("Number of short questions", 0, 20, 6)
        long_count = st.slider("Number of long questions", 0, 10, 3)
        flashcard_count = st.slider("Number of flashcards", 0, 30, 10)

        st.markdown("**Sections to generate**")
        include_summary = st.checkbox("Topic summary", value=True)
        include_concepts = st.checkbox("Key concepts and definitions", value=True)
        include_examples = st.checkbox("Worked examples", value=True)
        include_mcqs = st.checkbox("MCQs", value=True)
        include_short = st.checkbox("Short-answer questions", value=True)
        include_long = st.checkbox("Long / structured questions", value=True)
        include_flashcards = st.checkbox("Flashcards", value=True)
        include_revision = st.checkbox("Revision schedule", value=True)

    if st.button(
        "🚀 Generate personalized study pack",
        type="primary",
        use_container_width=True,
    ):
        api_key = get_api_key(api_key_input)
        selected_any = any([
            include_summary,
            include_concepts,
            include_examples,
            include_mcqs and mcq_count > 0,
            include_short and short_count > 0,
            include_long and long_count > 0,
            include_flashcards and flashcard_count > 0,
            include_revision,
        ])

        if not subject.strip() or not topic.strip():
            st.error("Please enter both a subject and a topic.")
        elif not api_key:
            st.error("Add your Groq API key in the sidebar or Streamlit Secrets.")
        elif not selected_any:
            st.error("Select at least one study-pack section.")
        else:
            learner_profile = {
                "name": learner_name.strip() or "Learner",
                "level": level,
                "prior_knowledge": prior_knowledge,
                "learning_goal": learning_goal.strip() or "Understand and revise the topic.",
                "available_study_time": available_time,
                "language": language,
            }
            requirements = {
                "subject": subject.strip(),
                "topic": topic.strip(),
                "exam_board_or_curriculum": curriculum.strip() or "Not specified",
                "syllabus_notes": syllabus_notes.strip() or "Not provided",
                "sections": {
                    "summary": include_summary,
                    "key_concepts": include_concepts,
                    "worked_examples": include_examples,
                    "mcqs": include_mcqs,
                    "short_questions": include_short,
                    "long_questions": include_long,
                    "flashcards": include_flashcards,
                    "revision_schedule": include_revision,
                },
                "counts": {
                    "mcqs": mcq_count if include_mcqs else 0,
                    "short_questions": short_count if include_short else 0,
                    "long_questions": long_count if include_long else 0,
                    "flashcards": flashcard_count if include_flashcards else 0,
                },
            }

            stage_names = [
                "Planning",
                "Content generation",
                "Assessment",
                "Review",
                "Refinement",
            ]
            progress = st.progress(0, text="Preparing workflow...")
            stage_status = st.empty()

            def on_stage(stage: str) -> None:
                index = stage_names.index(stage)
                progress.progress(
                    int(index / len(stage_names) * 100),
                    text=f"Stage {index + 1} of 5: {stage}",
                )
                stage_status.info(f"Running **{stage}** stage...")

            try:
                context = run_workflow(
                    learner_profile=learner_profile,
                    requirements=requirements,
                    api_key=api_key,
                    progress_callback=on_stage,
                )
                progress.progress(100, text="All five stages completed.")
                stage_status.success("Your personalized study pack is ready.")
                st.session_state["workflow_context"] = context
            except WorkflowStageError as exc:
                st.error(f"Workflow stopped at **{exc.stage}**: {exc}")
                st.info(
                    "Check the API key, internet connection, Groq model availability, "
                    "and account limits, then try again."
                )
            except Exception as exc:
                st.error(f"Unexpected error: {type(exc).__name__}: {exc}")

    context = st.session_state.get("workflow_context")
    if context:
        st.divider()
        st.header("Workflow results")

        stage_titles = [
            "1. Planning",
            "2. Content generation",
            "3. Assessment",
            "4. Review",
            "5. Refinement",
        ]
        cols = st.columns(5)
        for col, title in zip(cols, stage_titles):
            with col:
                st.success(title)

        final_tab, plan_tab, assessment_tab, review_tab, draft_tab, log_tab = st.tabs([
            "📘 Final study pack",
            "🧭 Plan",
            "📊 Assessment",
            "🔍 Review",
            "📝 Initial draft",
            "⚙️ Workflow log",
        ])

        with final_tab:
            st.markdown(context.final_pack or "No final output available.")
            st.download_button(
                "⬇️ Download study pack (.md)",
                data=context.final_pack or "",
                file_name="personalized_study_pack.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with plan_tab:
            st.json(context.plan or {})
        with assessment_tab:
            st.json(context.assessment or {})
        with review_tab:
            st.json(context.review or {})
        with draft_tab:
            st.markdown(context.draft or "")
        with log_tab:
            for entry in context.stage_log:
                st.write(f"**{entry['stage']} — {entry['status']}**")
                st.caption(entry["details"])

    st.divider()
    st.caption(
        "AI-generated content can contain mistakes. Verify important facts, formulas, "
        "and syllabus coverage against trusted learning materials."
    )


if __name__ == "__main__":
    main()
