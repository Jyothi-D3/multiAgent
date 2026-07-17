"""
Exercise 5 – Handle a Broken Handoff + Deployment Note
========================================================
Graph: START → analyst → scorer ──after_scorer──▶ verifier → END
                    ↑__________|  (retry loop, shared 3-iter cap from Ex4)

Model-answer features:
  • CandidateProfile Pydantic model — validates at Scorer boundary
  • Analyst drops 'skills' on attempt 0 to simulate broken handoff
  • after_scorer: pure router — scorecards present→verifier, else→analyst/human
  • revision_count shared with Ex4 cap (> 3 → human)
  • Total step budget = 15 (justified)
  • Deployment note as a formatted table

Run: python3 multi_agent/exercise5_boundary_validation.py
"""
from __future__ import annotations
import operator
import warnings
warnings.filterwarnings("ignore")

from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field, ValidationError, field_validator
from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph, START, END

from tools.parse_resume import parse_resume
from tools.score_candidate import score_candidate
from data import JOB_DESCRIPTION, SCORING_RUBRIC, CANDIDATES


# ── Constants ─────────────────────────────────────────────────────────────────
MAX_REVISIONS  = 3    # shared cap from Exercise 4
MAX_TOTAL_STEPS = 15  # total step budget across all agents
# Justification: 4 agents × 3 candidates × ~1 step = 12 expected steps.
# Adding 3 steps headroom for retries gives 15.
# This is the multi-agent version of Day 6's single-agent recursion_limit —
# it stops a routing bug from burning budget across the whole crew.


# ── Pydantic boundary model (model answer) ────────────────────────────────────

class CandidateProfile(BaseModel):
    """
    Validated at the Scorer's input boundary.
    If skills is missing → ValidationError → profile rejected, not scored.
    Matches model answer exactly.
    """
    skills:    List[str]   # required — the field that goes missing in the simulation
    years:     float       = Field(alias="years_experience", default=0.0)
    education: str         = ""
    projects:  List[str]   = []

    model_config = {"populate_by_name": True}

    @field_validator("skills")
    @classmethod
    def skills_must_be_list(cls, v: Any) -> List[str]:
        if not isinstance(v, list):
            raise ValueError(f"skills must be a list, got {type(v).__name__}")
        return v


# ── State ─────────────────────────────────────────────────────────────────────

class CrewState(TypedDict):
    jd:               dict
    candidates:       List[dict]
    parsed_profiles:  List[dict]
    scorecards:       Annotated[List[dict], operator.add]
    verified_scores:  List[dict]
    revision_count:   int          # single int, shared with Ex4 cap
    step_count:       int          # total step budget guard
    human_escalations: List[str]


# ── Node 1: Analyst — drops 'skills' on first attempt ────────────────────────

def analyst_node(state: CrewState) -> Dict[str, Any]:
    """
    Simulates a broken handoff on attempt 0 by dropping 'skills'.
    Heals automatically on attempt 1+.
    """
    step  = state.get("step_count", 0)
    rev   = state.get("revision_count", 0)
    name  = state["candidates"][0]["name"]
    resume = state["candidates"][0]["resume_text"]

    print(f"\n[Analyst] Parsing: {name}  (attempt {rev + 1}, step {step + 1}/{MAX_TOTAL_STEPS})")

    profile = parse_resume.invoke({"resume_text": resume})

    # ── SIMULATE FAULT on first attempt only ─────────────────────────────
    if rev == 0:
        profile = dict(profile)
        profile.pop("skills", None)
        print(f"  ⚠️  SIMULATED FAULT: 'skills' dropped from profile")
    else:
        print(f"  ✅ Skills present: {profile.get('skills', [])[:3]} ...")

    return {
        "parsed_profiles": [profile],
        "step_count": step + 1,
    }


# ── Node 2: Scorer — Pydantic boundary validation ────────────────────────────

def scorer_node(state: CrewState) -> Dict[str, Any]:
    """
    Validates incoming profile with CandidateProfile before scoring.
    On ValidationError: increments revision_count, returns no scorecard.
    after_scorer then routes back to analyst.
    Matches model answer:
        try:
            profile = CandidateProfile(**raw)
        except ValidationError:
            return {'revision_count': state.get('revision_count', 0) + 1}
        card = score_candidate(profile.model_dump(), rubric)
        return {'scorecards': [card]}
    """
    step = state.get("step_count", 0)
    rev  = state.get("revision_count", 0)

    # Step budget guard
    if step >= MAX_TOTAL_STEPS:
        print(f"\n[Scorer] ⛔ Step budget ({MAX_TOTAL_STEPS}) exhausted.")
        return {"step_count": step + 1}

    raw  = state["parsed_profiles"][0]    # seam — IndexError if Analyst skipped
    name = raw.get("name", "?")

    print(f"\n[Scorer] Validating: {name}  (attempt {rev + 1}, step {step + 1}/{MAX_TOTAL_STEPS})")

    # ── Pydantic boundary validation ─────────────────────────────────────
    try:
        CandidateProfile(**raw)
        print(f"  ✅ Pydantic validation PASSED — scoring...")
    except ValidationError as e:
        bad_fields = [str(err["loc"]) for err in e.errors()]
        print(f"  ❌ Pydantic validation FAILED — missing/invalid: {bad_fields}")
        print(f"     Rejecting profile. Incrementing revision_count → {rev + 1}")
        # Match model answer exactly: return revision_count increment, no scorecard
        return {"revision_count": rev + 1, "step_count": step + 1}

    card = score_candidate.invoke({"profile": raw, "rubric": state["jd"]["rubric"]})
    print(f"  → score={card.get('total_weighted_score'):.2f}  rec={card.get('recommendation')}")

    return {"scorecards": [card], "step_count": step + 1}


# ── Router: after_scorer — pure function, matches model answer exactly ────────

def after_scorer(state: CrewState) -> str:
    """
    Pure routing function. Matches model answer:
        if 'scorecards' present and non-empty  → 'verifier'
        if revision_count <= 3                 → 'analyst'   (send back)
        else                                   → 'human'     (escalate)
    """
    if state.get("scorecards"):
        print(f"\n[Router after_scorer] scorecard present → 'verifier'")
        return "verifier"
    if state.get("revision_count", 0) <= MAX_REVISIONS:
        print(f"\n[Router after_scorer] no scorecard, rev={state.get('revision_count')} → 'analyst'")
        return "analyst"
    print(f"\n[Router after_scorer] rev={state.get('revision_count')} > {MAX_REVISIONS} → 'human'")
    return "human"


# ── Node 3: Verifier (lightweight — re-uses Ex4 logic) ───────────────────────

def verifier_node(state: CrewState) -> Dict[str, Any]:
    card  = state["scorecards"][-1]
    name  = state["parsed_profiles"][0].get("name", "?")
    step  = state.get("step_count", 0)
    print(f"\n[Verifier] Accepting verified score for {name}: "
          f"{card.get('total_weighted_score'):.2f} {card.get('recommendation')}")
    vs = list(state.get("verified_scores", []))
    vs.append({**card, "ok": True})
    return {"verified_scores": vs, "step_count": step + 1}


# ── Node 4: Human escalation ──────────────────────────────────────────────────

def human_node(state: CrewState) -> Dict[str, Any]:
    name = state["parsed_profiles"][0].get("name", "?") if state.get("parsed_profiles") else "?"
    esc  = list(state.get("human_escalations", []))
    esc.append(name)
    print(f"\n[Human Gate] ⚠️  {name} escalated after {state.get('revision_count', 0)} "
          f"revision(s). Human reviewer required.")
    return {"human_escalations": esc}


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(CrewState)

    g.add_node("analyst",  analyst_node)
    g.add_node("scorer",   scorer_node)
    g.add_node("verifier", verifier_node)
    g.add_node("human",    human_node)

    g.add_edge(START,      "analyst")
    g.add_edge("analyst",  "scorer")

    # Conditional after scorer: valid→verifier, invalid→analyst or human
    g.add_conditional_edges(
        "scorer",
        after_scorer,
        {"verifier": "verifier", "analyst": "analyst", "human": "human"},
    )

    g.add_edge("verifier", END)
    g.add_edge("human",    END)

    return g.compile()


# ── Deployment note as table (model answer) ───────────────────────────────────

DEPLOYMENT_NOTE = """
╔═══════════════╦══════════════════════════════════════════════════════════════╗
║   Concern     ║  What to do                                                  ║
╠═══════════════╬══════════════════════════════════════════════════════════════╣
║  Cost         ║  ~3–4× Day 6 token spend — one LLM call per agent per       ║
║               ║  candidate. Justify each agent; drop the Verifier for       ║
║               ║  clearly non-borderline candidates.                         ║
╠═══════════════╬══════════════════════════════════════════════════════════════╣
║  Latency      ║  Parallelise independent work: score the three candidates   ║
║               ║  concurrently rather than in sequence. Keep the Verifier    ║
║               ║  detour only where it fires (borderline band).              ║
╠═══════════════╬══════════════════════════════════════════════════════════════╣
║  Observability║  Attach one run_id per candidate and trace it across every  ║
║               ║  node so a wrong shortlist points to the agent that caused  ║
║               ║  it. Full tracing and metrics are covered in Session 2.     ║
╠═══════════════╬══════════════════════════════════════════════════════════════╣
║  Human gate   ║  The approval gate sits after the Verifier and before the   ║
║               ║  Scheduler. propose_interview never fires without a human — ║
║               ║  the same rule as Day 6, now guarding the crew's output.    ║
╚═══════════════╩══════════════════════════════════════════════════════════════╝
"""

STEP_BUDGET_JUSTIFICATION = f"""
Total step budget: MAX_TOTAL_STEPS = {MAX_TOTAL_STEPS}
Justification:
  4 agents × 3 candidates × ~1 step each = 12 expected steps.
  +3 steps headroom for retries and the Verifier detour = 15.
  This is the multi-agent version of Day 6's single-agent recursion_limit.
  The number matters less than having one — it stops a routing bug
  from burning the entire budget across the crew.
"""


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = build_graph()

    # Run on Rahul — borderline candidate, will hit broken handoff then heal
    name   = CANDIDATES["Rahul"]["name"]
    resume = CANDIDATES["Rahul"]["resume"]

    print("=" * 60)
    print("Exercise 5 — Broken Handoff + Pydantic Boundary Validation")
    print(f"Candidate: {name}")
    print("=" * 60)
    print("\nSimulated fault: 'skills' dropped from profile on attempt 1.")
    print("Expected flow:")
    print("  Analyst[attempt 1] → Scorer[FAIL: skills missing] → Analyst[attempt 2]")
    print("  → Scorer[PASS: Pydantic OK] → Verifier → END\n")

    initial: CrewState = {
        "jd":               {"rubric": SCORING_RUBRIC},
        "candidates":       [{"name": name, "resume_text": resume}],
        "parsed_profiles":  [],
        "scorecards":       [],
        "verified_scores":  [],
        "revision_count":   0,
        "step_count":       0,
        "human_escalations": [],
    }

    result = app.invoke(initial, config={"recursion_limit": 20})

    sc = result.get("scorecards", [])
    vs = result.get("verified_scores", [])
    print("\n--- RESULT ---")
    print(f"  Final score     : {sc[-1].get('total_weighted_score'):.2f if sc else 'N/A'}")
    print(f"  Recommendation  : {sc[-1].get('recommendation') if sc else 'N/A'}")
    print(f"  Verified ok     : {vs[-1].get('ok') if vs else 'N/A'}")
    print(f"  Revisions used  : {result.get('revision_count', 0)} / {MAX_REVISIONS}")
    print(f"  Steps used      : {result.get('step_count', 0)} / {MAX_TOTAL_STEPS}")
    if result.get("human_escalations"):
        print(f"  Human escalated : {result['human_escalations']}")

    print("\n--- Step Budget ---")
    print(STEP_BUDGET_JUSTIFICATION)

    print("--- Deployment Note ---")
    print(DEPLOYMENT_NOTE)

    print("✅  Exercise 5 complete.")
