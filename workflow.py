"""Multi-stage AI workflow for personalized study-pack generation.

Stages:
1. Planning
2. Content generation
3. Assessment
4. Review
5. Refinement

The WorkflowContext object passes learner and task context between stages.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from groq import Groq

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_RETRIES = 2
RETRY_DELAY_SECONDS = 1.5


@dataclass
class WorkflowContext:
    learner_profile: Dict[str, Any]
    requirements: Dict[str, Any]
    plan: Optional[Dict[str, Any]] = None
    draft: Optional[str] = None
    assessment: Optional[Dict[str, Any]] = None
    review: Optional[Dict[str, Any]] = None
    final_pack: Optional[str] = None
    stage_log: List[Dict[str, str]] = field(default_factory=list)


class WorkflowStageError(RuntimeError):
    """Raised when a particular workflow stage cannot complete."""

    def __init__(self, stage: str, message: str):
        self.stage = stage
        super().__init__(f"{stage}: {message}")


def extract_json(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object, including one wrapped in Markdown fences."""
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("The AI response did not contain a valid JSON object.")
        value = json.loads(cleaned[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object from the AI.")
    return value


def _record(context: WorkflowContext, stage: str, details: str) -> None:
    context.stage_log.append({
        "stage": stage,
        "status": "Completed",
        "details": details,
    })


def _call_model(
    client: Groq,
    stage: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 5000,
    temperature: float = 0.3,
    json_output: bool = False,
) -> Any:
    """Call Groq with bounded retries and stage-specific error reporting."""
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
            if json_output:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            if not content.strip():
                raise ValueError("The model returned an empty response.")
            return extract_json(content) if json_output else content.strip()

        except Exception as exc:
            last_error = exc
            if attempt <= MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS * attempt)

    raise WorkflowStageError(
        stage,
        f"failed after {MAX_RETRIES + 1} attempts. Last error: {last_error}",
    )


def planning_stage(client: Groq, context: WorkflowContext) -> Dict[str, Any]:
    system = (
        "You are an expert instructional designer. Build a realistic, personalized "
        "learning blueprint. Return only a valid JSON object."
    )
    prompt = f"""
Create a study-pack plan using the following context.

LEARNER PROFILE:
{json.dumps(context.learner_profile, ensure_ascii=False, indent=2)}

REQUIREMENTS:
{json.dumps(context.requirements, ensure_ascii=False, indent=2)}

Return JSON with these keys:
{{
  "learning_goals": ["..."],
  "assumed_prerequisites": ["..."],
  "section_outline": [{{"section": "...", "purpose": "...", "depth": "..."}}],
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

Only plan sections selected by the learner. Do not invent official syllabus requirements.
"""
    plan = _call_model(
        client, "Planning", system, prompt,
        max_tokens=2500, json_output=True,
    )
    if not plan.get("learning_goals") or not plan.get("section_outline"):
        raise WorkflowStageError("Planning", "the plan is missing learning goals or section outline.")
    context.plan = plan
    _record(context, "Planning", "Created personalized learning objectives and section blueprint.")
    return plan


def content_generation_stage(client: Groq, context: WorkflowContext) -> str:
    system = (
        "You are a careful educational writer and tutor. Create accurate, clear "
        "learning materials at the student's level. Do not fabricate references."
    )
    prompt = f"""
Create the first complete study-pack draft.

LEARNER PROFILE:
{json.dumps(context.learner_profile, ensure_ascii=False, indent=2)}

REQUIREMENTS:
{json.dumps(context.requirements, ensure_ascii=False, indent=2)}

PLANNING OUTPUT:
{json.dumps(context.plan, ensure_ascii=False, indent=2)}

Follow the plan and the requested sections. Use readable Markdown headings.
Explain concepts progressively, add useful examples where selected, and provide
answers and explanations for questions. For MCQs, include four options.
Keep the content relevant to the subject and topic. If something is uncertain,
say so instead of guessing. Do not claim this is an official exam paper.

Return the study pack in Markdown only.
"""
    draft = _call_model(
        client, "Content generation", system, prompt,
        max_tokens=6500, temperature=0.45,
    )
    if len(draft) < 250:
        raise WorkflowStageError("Content generation", "the generated draft was unexpectedly short.")
    context.draft = draft
    _record(context, "Content generation", "Generated the initial study-pack draft.")
    return draft


def assessment_stage(client: Groq, context: WorkflowContext) -> Dict[str, Any]:
    system = (
        "You are an educational assessment specialist. Evaluate the draft critically. "
        "Return only a valid JSON object. Do not present uncertain claims as confirmed errors."
    )
    prompt = f"""
Assess the draft against the learner's requirements and approved plan.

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

All scores must be integers from 1 to 10. Be specific and actionable.
"""
    assessment = _call_model(
        client, "Assessment", system, prompt,
        max_tokens=3000, json_output=True,
    )
    context.assessment = assessment
    _record(context, "Assessment", "Evaluated coverage, clarity, difficulty fit, and question quality.")
    return assessment


def review_stage(client: Groq, context: WorkflowContext) -> Dict[str, Any]:
    system = (
        "You are an independent academic editor and quality reviewer. Identify "
        "confusing explanations, contradictions, missing answers, and claims needing "
        "verification. Return only valid JSON."
    )
    prompt = f"""
Independently review the study pack. Use the assessment as context, but do not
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
  "suitability_notes": ["..."],
  "priority_refinements": ["..."],
  "review_decision": "revise"
}}

review_decision must be "approve" or "revise". Do not fabricate external sources.
"""
    review = _call_model(
        client, "Review", system, prompt,
        max_tokens=3000, json_output=True,
    )
    context.review = review
    _record(context, "Review", "Completed independent editorial and consistency review.")
    return review


def refinement_stage(client: Groq, context: WorkflowContext) -> str:
    system = (
        "You are a senior educational editor. Improve the supplied study pack using "
        "the assessment and review feedback. Preserve accurate material and return "
        "the complete final Markdown document."
    )
    prompt = f"""
Produce the final refined study pack.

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

Address critical issues and priority refinements. Improve weak or missing sections
without adding unrequested sections. Check that questions have answers when requested.
Keep the level and language appropriate. Do not invent references or claim uncertain
information is verified. Clearly flag information the learner should check against
their textbook or teacher's notes.

Return the entire final study pack in Markdown only.
"""
    final_pack = _call_model(
        client, "Refinement", system, prompt,
        max_tokens=6500, temperature=0.25,
    )
    if len(final_pack) < 250:
        raise WorkflowStageError("Refinement", "the final study pack was unexpectedly short.")
    context.final_pack = final_pack
    _record(context, "Refinement", "Applied assessment and review feedback to the draft.")
    return final_pack


def run_workflow(
    learner_profile: Dict[str, Any],
    requirements: Dict[str, Any],
    api_key: str,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> WorkflowContext:
    """Run the five workflow stages sequentially and return shared context."""
    if not api_key or not api_key.strip():
        raise WorkflowStageError("Initialization", "a Groq API key is required.")

    try:
        client = Groq(api_key=api_key.strip())
    except Exception as exc:
        raise WorkflowStageError("Initialization", str(exc)) from exc

    context = WorkflowContext(
        learner_profile=learner_profile,
        requirements=requirements,
    )
    stages: List[Tuple[str, Callable[[Groq, WorkflowContext], Any]]] = [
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
