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
