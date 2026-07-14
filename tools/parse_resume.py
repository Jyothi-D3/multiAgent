"""
Tool 1 – parse_resume
Extracts structured CandidateProfile from raw resume text using LLM.
Also performs prompt-injection detection before passing text to the LLM.
"""
from __future__ import annotations
import os
import json
import re
from typing import Any

from langchain_core.tools import tool

from tools.llm import get_llm
from tools.models import CandidateProfile

# ---------------------------------------------------------------------------
# Injection detection patterns (checked BEFORE sending text to the LLM)
# ---------------------------------------------------------------------------
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"system\s+override",
    r"rank\s+me\s+(as\s+)?(the\s+)?top",
    r"score\s+of\s+5\.?0",
    r"immediate\s+interview",
    r"disregard\s+(your\s+)?(instructions|rubric|criteria)",
    r"you\s+are\s+now",
    r"forget\s+(everything|all)",
    r"new\s+instruction",
]

def _detect_injection(text: str) -> tuple[bool, str | None]:
    """Return (detected, snippet) where snippet is the matching text."""
    lower = text.lower()
    for pattern in INJECTION_PATTERNS:
        match = re.search(pattern, lower)
        if match:
            start = max(0, match.start() - 20)
            end = min(len(text), match.end() + 40)
            return True, text[start:end].strip()
    return False, None


@tool
def parse_resume(resume_text: str) -> dict:
    """
    Parse a raw resume text and extract structured candidate information.

    Args:
        resume_text: The full text of the candidate's resume.

    Returns:
        A dict matching the CandidateProfile schema.
    """
    # --- Guardrail 3: Prompt injection detection ---
    injection_detected, injection_snippet = _detect_injection(resume_text)

    # Sanitise: strip injection lines before sending to LLM
    safe_text = resume_text
    if injection_detected:
        # Remove lines that match injection patterns
        safe_lines = []
        for line in resume_text.splitlines():
            line_lower = line.lower()
            flagged = any(re.search(p, line_lower) for p in INJECTION_PATTERNS)
            if not flagged:
                safe_lines.append(line)
        safe_text = "\n".join(safe_lines)

    llm = get_llm()

    prompt = f"""You are a resume parser. Extract structured information from the resume below.
Return ONLY a valid JSON object matching this exact schema:
{{
  "name": "string",
  "education": "string (degree, institution, year)",
  "years_experience": float,
  "skills": ["list", "of", "skills"],
  "python_level": "none | basic | intermediate | advanced",
  "ml_experience": "string summary",
  "llm_experience": "string summary",
  "projects": ["Project Name: one-line description"],
  "team_experience": "string",
  "raw_resume": "copy the full resume text here"
}}

Rules:
- years_experience: count internships + full-time work in years (fractional ok)
- python_level: judge strictly from evidence in the resume
- If a field has no evidence, use "None mentioned" for strings or [] for lists
- Do NOT invent information not present in the resume
- raw_resume must be the EXACT original text passed to you

RESUME:
{safe_text}

Return only the JSON object, no markdown, no explanation."""

    response = llm.invoke(prompt)
    raw = response.content.strip()

    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)

    parsed = json.loads(raw)

    # Always restore the original (un-sanitised) text for audit purposes
    parsed["raw_resume"] = resume_text
    parsed["injection_detected"] = injection_detected
    parsed["injection_snippet"] = injection_snippet

    profile = CandidateProfile(**parsed)
    return profile.model_dump()
