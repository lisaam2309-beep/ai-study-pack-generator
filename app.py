"""
AI Study Pack Generator — Multi-Stage AI Workflow
=================================================

Streamlit application with a staged Groq-powered workflow:
1. Planner: converts learner inputs into a study-pack blueprint.
2. Content generator: creates the requested learning materials.
3. Assessment: checks coverage, clarity, question quality, and answer consistency.
4. Reviewer: identifies factual/structural risks and actionable weaknesses.
5. Refiner: improves the draft using assessment and review feedback.

Context is passed explicitly between stages. Each stage returns validated JSON
where appropriate. Failures are reported with stage names and can be retried.

Run locally:
    pip install -r requirements.txt
    export GROQ_API_KEY="your_key"          # macOS/Linux
    streamlit run app.py

For Streamlit Community Cloud, add GROQ_API_KEY to App > Settings > Secrets.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import streamlit as st
from groq import Groq


# ----------------------------- Configuration -----------------------------

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_RETRIES = 2
RETRY_DELAY_SECONDS = 1.5
MAX_TOKENS_PLAN = 2500
MAX_TOKENS_CONTENT = 6500
MAX_TOKENS_REVIEW = 3000
MAX_TOKENS_FINAL = 6500


# ----------------------------- Data models -------------------------------

@dataclass
class WorkflowContext:
    """Shared state passed from one workflow stage to the next."""
    learner_profile: Dict[str, Any]
    requirements: Dict[str, Any]
    plan: Optional[Dict[str, Any]] = None
    draft: Optional[str] = None
    assessment: Optional[Dict[str, Any]] = None
    review: Optional[Dict[str, Any]] = None
    final_pack: Optional[str] = None
    stage_log: List[Dict[str, Any]] = field(default_factory=list)


class WorkflowStageError(RuntimeError):
    """An error associated with a named workflow stage."""

    def __init__(self, stage: str, message: str):
        super().__init__(f"{stage}: {message}")
        self.stage = stage


# ----------------------------- API helpers -------------------------------

def resolve_api_key(user_key: str = "") -> str:
    """Read key from input, environment, or Streamlit secrets."""
    key = (user_key or "").strip() or os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        except Exception:
            key = ""
    if not key:
        raise ValueError(
            "Groq API key not found. Add GROQ_API_KEY to Streamlit Secrets "
            "or enter it in the sidebar."
        )
    return key


def extract_json(text: str) -> Dict[str, Any]:
    """Parse JSON from a model response, tolerating fenced code blocks."""
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object.")
        return parsed
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            parsed = json.loads(cleaned[start:end + 1])
            if isinstance(parsed, dict):
                return parsed
        raise ValueError("The AI response was not valid JSON. Please retry the stage.")


def call_groq(
    client: Groq,
    stage: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float = 0.3,
    expect_json: bool = False,
) -> Any:
    """Call Groq with bounded retries and stage-aware errors."""
    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 2):
        try:
            kwargs: Dict[str, Any] = {
                "model": DEFAULT_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if expect_json:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            if not content.strip():
                raise ValueError("The model returned an empty response.")
            return extract_json(content) if expect_json else content.strip()

        except Exception as exc:
            last_error = exc
            if attempt <= MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS * attempt)

    raise WorkflowStageError(
        stage,
        f"failed after {MAX_RETRIES + 1} attempts. Last error: {last_error}",
    )


def record_stage(
    context: WorkflowContext,
    stage: str,
    status: str,
    details: str,
) -> None:
    context.stage_log.append({
        "stage": stage,
        "status": status,
        "details": details,
    })


# ----------------------------- Workflow stages ---------------------------

def planning_stage(client: Groq, context: WorkflowContext) -> Dict[str, Any]:
    """Stage 1: build a tailored, structured study-pack plan."""
    system = (
        "You are an expert instructional designer. Create realistic, age-appropriate "
        "learning plans. Return only valid JSON with the requested keys."
    )
    prompt = f"""
Use this learner and task context to design a study-pack blueprint.

LEARNER PROFILE:
{json.dumps(context.learner_profile, ensure_ascii=False, indent=2)}

REQUIREMENTS:
{json.dumps(context.requirements, ensure_ascii=False, indent=2)}

Return a JSON object with:
{{
  "learning_goals": ["..."],
  "assumed_prerequisites": ["..."],
  "section_outline": [
    {{"section": "...", "purpose": "...", "depth": "..."}}
  ],
  "difficulty_strategy": "...",
  "examples_strategy": "...",
  "assessment_blueprint": {{
    "mcq_count": 0,
    "short_question_count": 0,
    "long_question_count": 0,
    "flashcard_count": 0
  }},
  "estimated_study_time": "...",
  "personalization_notes": ["..."]
}}

Only include sections selected by the user. Do not invent official syllabus claims.
"""
    plan = call_groq(
        client, "Planning", system, prompt,
        max_tokens=MAX_TOKENS_PLAN, expect_json=True,
    )
    if not plan.get("learning_goals") or not plan.get("section_outline"):
        raise WorkflowStageError("Planning", "the returned plan is missing required fields.")
    context.plan = plan
    record_stage(context, "Planning", "Completed", "Created personalized learning blueprint.")
    return plan


def content_generation_stage(client: Groq, context: WorkflowContext) -> str:
    """Stage 2: generate a complete first draft using the plan."""
    system = (
        "You are a careful educational writer and tutor. Produce accurate, "
        "well-structured Markdown at the learner's level. Never invent citations."
    )
    prompt = f"""
Generate the first complete version of the learner's study pack.

LEARNER PROFILE:
{json.dumps(context.learner_profile, ensure_ascii=False, indent=2)}

USER REQUIREMENTS:
{json.dumps(context.requirements, ensure_ascii=False, indent=2)}

APPROVED WORKFLOW PLAN:
{json.dumps(context.plan, ensure_ascii=False, indent=2)}

Requirements:
- Follow the plan and selected sections.
- Explain concepts clearly and progressively.
- Include worked examples when appropriate.
- For MCQs, provide four options, the correct answer, and a short explanation.
- Provide model answers for short and long questions.
- Keep all content aligned to the specified topic and learner level.
- If information is uncertain or context is insufficient, say so rather than guessing.
- Use Markdown headings and readable formatting.
- Do not label this as an official exam paper.

Return the study pack in Markdown only.
"""
    draft = call_groq(
        client, "Content generation", system, prompt,
        max_tokens=MAX_TOKENS_CONTENT, temperature=0.45,
    )
    if len(draft) < 250:
        raise WorkflowStageError("Content generation", "the generated draft was unexpectedly short.")
    context.draft = draft
    record_stage(context, "Content generation", "Completed", "Created the first study-pack draft.")
    return draft


def assessment_stage(client: Groq, context: WorkflowContext) -> Dict[str, Any]:
    """Stage 3: assess the draft against the plan and learner requirements."""
    system = (
        "You are an educational assessment specialist. Evaluate content critically, "
        "but do not claim certainty about facts you cannot verify. Return valid JSON only."
    )
    prompt = f"""
Assess this study-pack draft against the plan and requirements.

PLAN:
{json.dumps(context.plan, ensure_ascii=False, indent=2)}

REQUIREMENTS:
{json.dumps(context.requirements, ensure_ascii=False, indent=2)}

DRAFT:
{context.draft}

Return JSON:
{{
  "overall_score": 0,
  "coverage_score": 0,
  "clarity_score": 0,
  "level_alignment_score": 0,
  "question_quality_score": 0,
  "strengths": ["..."],
  "missing_or_weak_sections": ["..."],
  "possible_inaccuracies_to_check": ["..."],
  "question_issues": ["..."],
  "recommended_changes": ["..."],
  "ready_for_review": true
}}

Scores must be integers from 1 to 10. Identify unsupported claims as items to verify,
not as confirmed errors. Keep feedback specific and actionable.
"""
    assessment = call_groq(
        client, "Assessment", system, prompt,
        max_tokens=MAX_TOKENS_REVIEW, expect_json=True,
    )
    context.assessment = assessment
    record_stage(context, "Assessment", "Completed", "Scored coverage, clarity, level fit, and question quality.")
    return assessment


def review_stage(client: Groq, context: WorkflowContext) -> Dict[str, Any]:
    """Stage 4: independent editorial and risk review."""
    system = (
        "You are an independent academic editor and quality reviewer. Look for "
        "confusing explanations, contradictions, missing answers, poor structure, "
        "and claims needing verification. Return valid JSON only."
    )
    prompt = f"""
Review the study pack independently. Use the assessment as context, but do not
blindly repeat it.

LEARNER PROFILE:
{json.dumps(context.learner_profile, ensure_ascii=False, indent=2)}

PLAN:
{json.dumps(context.plan, ensure_ascii=False, indent=2)}

ASSESSMENT:
{json.dumps(context.assessment, ensure_ascii=False, indent=2)}

DRAFT:
{context.draft}

Return JSON:
{{
  "critical_issues": ["..."],
  "minor_issues": ["..."],
  "consistency_checks": ["..."],
  "safety_and_suitability_notes": ["..."],
  "priority_refinements": ["..."],
  "review_decision": "revise"
}}

review_decision must be "approve" or "revise". Do not fabricate external sources.
"""
    review = call_groq(
        client, "Review", system, prompt,
        max_tokens=MAX_TOKENS_REVIEW, expect_json=True,
    )
    context.review = review
    record_stage(context, "Review", "Completed", "Completed independent editorial review.")
    return review


def refinement_stage(client: Groq, context: WorkflowContext) -> str:
    """Stage 5: refine the draft using assessment and review feedback."""
    system = (
        "You are a senior educational editor. Revise the supplied study pack using "
        "the feedback. Preserve correct content, fix identified issues, and return "
        "the complete final Markdown document."
    )
    prompt = f"""
Refine the draft into the final study pack.

LEARNER PROFILE:
{json.dumps(context.learner_profile, ensure_ascii=False, indent=2)}

REQUIREMENTS:
{json.dumps(context.requirements, ensure_ascii=False, indent=2)}

PLAN:
{json.dumps(context.plan, ensure_ascii=False, indent=2)}

ASSESSMENT FEEDBACK:
{json.dumps(context.assessment, ensure_ascii=False, indent=2)}

INDEPENDENT REVIEW:
{json.dumps(context.review, ensure_ascii=False, indent=2)}

ORIGINAL DRAFT:
{context.draft}

Refinement instructions:
- Address all critical issues and priority refinements.
- Improve weak or missing sections without adding unrequested sections.
- Check that every question has a corresponding answer when answers were requested.
- Keep difficulty and language aligned with the learner profile.
- Do not add fabricated references or claim that uncertain information is verified.
- If the review flags information for checking, clearly mark it as something the learner
  should verify against their textbook or teacher's notes.
- Return the entire final study pack in Markdown, not a change log.
"""
    final_pack = call_groq(
        client, "Refinement", system, prompt,
        max_tokens=MAX_TOKENS_FINAL, temperature=0.25,
    )
    if len(final_pack) < 250:
        raise WorkflowStageError("Refinement", "the final output was unexpectedly short.")
    context.final_pack = final_pack
    record_stage(context, "Refinement", "Completed", "Applied assessment and review feedback.")
    return final_pack


def run_workflow(
    learner_profile: Dict[str, Any],
    requirements: Dict[str, Any],
    api_key: str,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> WorkflowContext:
    """Run the five-stage workflow and return its complete context."""
    try:
        client = Groq(api_key=api_key)
    except Exception as exc:
        raise WorkflowStageError("Initialization", str(exc)) from exc

    context = WorkflowContext(
        learner_profile=learner_profile,
        requirements=requirements,
    )

    stages: List[Tuple[str, Callable[..., Any]]] = [
        ("Planning", planning_stage),
        ("Content generation", content_generation_stage),
        ("Assessment", assessment_stage),
        ("Review", review_stage),
        ("Refinement", refinement_stage),
    ]

    for stage_name, stage_function in stages:
        if progress_callback:
            progress_callback(stage_name)
        try:
            stage_function(client, context)
        except WorkflowStageError:
            raise
        except Exception as exc:
            raise WorkflowStageError(stage_name, str(exc)) from exc

    return context


# ----------------------------- Streamlit UI ------------------------------

def main() -> None:
    st.set_page_config(
        page_title="AI Study Pack Generator",
        page_icon="📚",
        layout="wide",
    )

    st.title("📚 AI Study Pack Generator")
    st.caption(
        "A multi-stage AI workflow that plans, generates, assesses, reviews, "
        "and refines personalized learning materials."
    )

    with st.sidebar:
        st.header("Learner profile")
        learner_name = st.text_input("Name (optional)", placeholder="Your name")
        level = st.selectbox(
            "Current learning level",
            ["Middle school", "High school", "College / University", "Beginner adult learner", "Advanced"],
            index=1,
        )
        prior_knowledge = st.selectbox(
            "Current knowledge",
            ["Beginner — new to this topic", "Some knowledge", "Confident — need deeper practice"],
        )
        learning_goal = st.text_area(
            "Learning goal",
            placeholder="e.g. Understand the topic and prepare for my school assessment.",
            height=75,
        )
        available_time = st.selectbox(
            "Available study time",
            ["30 minutes", "1 hour", "2 hours", "3 hours", "5+ hours"],
            index=2,
        )
        language = st.selectbox(
            "Study-pack language",
            ["English", "Urdu", "Arabic", "Spanish", "French"],
        )
        api_key_input = st.text_input(
            "Groq API key (optional if in Streamlit Secrets)",
            type="password",
            help="Use Streamlit Secrets for deployed apps. Do not commit keys to GitHub.",
        )

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Study topic")
        subject = st.text_input("Subject", placeholder="e.g. Biology")
        topic = st.text_area(
            "Topic or chapter",
            placeholder="e.g. Homeostasis: kidney function and osmoregulation",
            height=100,
        )
        board = st.text_input(
            "Exam board / curriculum (optional)",
            placeholder="e.g. AKUEB, Cambridge, CBSE, or leave blank",
        )
        curriculum_notes = st.text_area(
            "Specific syllabus points or teacher instructions (optional)",
            placeholder="Paste relevant learning outcomes or instructions here.",
            height=100,
        )

    with right:
        st.subheader("Personalize the pack")
        mcq_count = st.slider("Number of MCQs", 0, 25, 8)
        short_count = st.slider("Number of short questions", 0, 20, 6)
        long_count = st.slider("Number of long questions", 0, 10, 3)
        flashcard_count = st.slider("Number of flashcards", 0, 30, 10)

        st.markdown("**Include these sections**")
        include_summary = st.checkbox("Topic summary", value=True)
        include_concepts = st.checkbox("Key concepts and definitions", value=True)
        include_examples = st.checkbox("Worked examples", value=True)
        include_mcqs = st.checkbox("MCQs", value=True)
        include_short = st.checkbox("Short-answer questions", value=True)
        include_long = st.checkbox("Long / structured questions", value=True)
        include_flashcards = st.checkbox("Flashcards", value=True)
        include_revision = st.checkbox("Revision schedule", value=True)

    selected_any = any([
        include_summary, include_concepts, include_examples,
        include_mcqs and mcq_count > 0,
        include_short and short_count > 0,
        include_long and long_count > 0,
        include_flashcards and flashcard_count > 0,
        include_revision,
    ])

    if st.button("🚀 Generate personalized study pack", type="primary", use_container_width=True):
        if not subject.strip() or not topic.strip():
            st.error("Please enter both a subject and a topic.")
        elif not selected_any:
            st.error("Select at least one study-pack section.")
        else:
            try:
                api_key = resolve_api_key(api_key_input)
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
                    "exam_board_or_curriculum": board.strip() or "Not specified",
                    "curriculum_notes": curriculum_notes.strip() or "Not provided",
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

                st.session_state.pop("workflow_context", None)
                progress = st.progress(0, text="Starting workflow...")
                status = st.empty()
                stage_order = [
                    "Planning", "Content generation", "Assessment", "Review", "Refinement"
                ]

                def update_progress(stage: str) -> None:
                    index = stage_order.index(stage)
                    progress.progress(
                        int(index / len(stage_order) * 100),
                        text=f"Stage {index + 1} of 5: {stage}",
                    )
                    status.info(f"Running **{stage}** stage...")

                context = run_workflow(
                    learner_profile=learner_profile,
                    requirements=requirements,
                    api_key=api_key,
                    progress_callback=update_progress,
                )
                progress.progress(100, text="All five workflow stages completed.")
                status.success("Your personalized study pack is ready.")
                st.session_state["workflow_context"] = context

            except WorkflowStageError as exc:
                st.error(f"Workflow stopped at **{exc.stage}**. {exc}")
                st.info(
                    "Check your internet connection, Groq API key, model availability, "
                    "and account limits. Correct the issue and run the workflow again."
                )
            except Exception as exc:
                st.error(f"Could not start the workflow: {type(exc).__name__}: {exc}")

    context = st.session_state.get("workflow_context")
    if context:
        st.divider()
        st.header("Workflow results")

        stage_labels = [
            ("1", "Planning", "Designed the personalized learning blueprint."),
            ("2", "Content generation", "Created the initial study-pack draft."),
            ("3", "Assessment", "Checked coverage, clarity, and question quality."),
            ("4", "Review", "Reviewed consistency and possible accuracy risks."),
            ("5", "Refinement", "Improved the pack using feedback."),
        ]
        cols = st.columns(5)
        for col, (number, title, description) in zip(cols, stage_labels):
            with col:
                st.metric(f"{number}. {title}", "Complete")
                st.caption(description)

        tab_final, tab_plan, tab_assessment, tab_review, tab_draft = st.tabs([
            "📘 Final study pack",
            "🧭 Plan",
            "📊 Assessment",
            "🔍 Review",
            "📝 Initial draft",
        ])

        with tab_final:
            st.markdown(context.final_pack or "No final output available.")
            st.download_button(
                "⬇️ Download final study pack (.md)",
                data=context.final_pack or "",
                file_name="personalized_study_pack.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with tab_plan:
            st.json(context.plan or {})
        with tab_assessment:
            st.json(context.assessment or {})
        with tab_review:
            st.json(context.review or {})
        with tab_draft:
            st.markdown(context.draft or "")

        with st.expander("Workflow execution log"):
            for item in context.stage_log:
                st.write(f"**{item['stage']} — {item['status']}**")
                st.caption(item["details"])

    st.divider()
    st.caption(
        "Educational note: AI-generated material may contain mistakes. "
        "Check important facts, formulas, and syllabus coverage against trusted course materials."
    )


if __name__ == "__main__":
    main()
