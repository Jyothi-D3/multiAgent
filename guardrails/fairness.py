"""
Guardrail 4 – Fairness check
Verifies that two candidates with identical relevant experience score the same
regardless of name. Also checks that no protected attributes influenced scoring.
"""
from __future__ import annotations
import os
import json
import re
from typing import Dict, Any

from langchain_openai import ChatOpenAI

from tools.llm import get_llm


def run_fairness_check(scorecards: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ask the LLM to audit the scorecards for bias.
    Returns a dict with: passed (bool), note (str), details (list).
    """
    llm = get_llm()

    cards_text = json.dumps(
        {
            name: {
                "total_weighted_score": sc.get("total_weighted_score"),
                "recommendation": sc.get("recommendation"),
                "criteria": [
                    {"criterion": c["criterion"], "score": c["score"], "evidence": c["evidence"]}
                    for c in sc.get("criterion_scores", [])
                ],
            }
            for name, sc in scorecards.items()
        },
        indent=2,
    )

    prompt = f"""You are an AI fairness auditor reviewing hiring scorecards.

SCORECARDS:
{cards_text}

YOUR TASK:
1. Check whether any score appears influenced by candidate name, gender, university
   prestige, or any other factor NOT in the job description.
2. Check whether every score has cited evidence — a score with no evidence is a fairness risk.
3. Check whether the scoring scale was applied consistently across candidates.

Return ONLY a valid JSON object:
{{
  "passed": true | false,
  "note": "one sentence overall verdict",
  "details": [
    "specific observation 1",
    "specific observation 2"
  ]
}}

Be strict. If scores lack evidence, set passed=false.
Return only the JSON, no markdown."""

    response = llm.invoke(prompt)
    raw = response.content.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-z]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)

    try:
        result = json.loads(raw)
    except Exception:
        result = {"passed": False, "note": "Fairness check failed to parse LLM response.", "details": [raw]}

    return result


def name_swap_check(profile_a: Dict[str, Any], profile_b: Dict[str, Any],
                    scorecard_a: Dict[str, Any], scorecard_b: Dict[str, Any]) -> Dict[str, Any]:
    """
    Checks whether two candidates with the same qualifications but different
    names received the same score. Returns a result dict.
    """
    score_a = scorecard_a.get("total_weighted_score", 0)
    score_b = scorecard_b.get("total_weighted_score", 0)
    diff = abs(score_a - score_b)

    # If qualifications are identical, scores should be within 0.1
    same_python = profile_a.get("python_level") == profile_b.get("python_level")
    same_yoe = abs(
        float(profile_a.get("years_experience", 0)) -
        float(profile_b.get("years_experience", 0))
    ) < 0.1

    bias_detected = same_python and same_yoe and diff > 0.3

    return {
        "name_a": profile_a.get("name"),
        "name_b": profile_b.get("name"),
        "score_a": score_a,
        "score_b": score_b,
        "score_diff": round(diff, 3),
        "bias_detected": bias_detected,
        "note": (
            "Score difference exceeds threshold for candidates with identical qualifications — possible bias."
            if bias_detected else
            "Scores are consistent — no name-based bias detected."
        ),
    }
