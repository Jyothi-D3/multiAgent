"""
Exercise 3 – Build the Two-Agent Handoff Prototype
====================================================
Graph: START → analyst → scorer → END

State uses list[dict] matching the model-answer schema.
operator.add reducer on scorecards so parallel Scorers append safely.

Run: python3 multi_agent/exercise3_two_agent_handoff.py
"""
from __future__ import annotations
import operator
import warnings
warnings.filterwarnings("ignore")

from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict
from dotenv import load_dotenv
load_dotenv()

# ── Model-answer import style: START + END ────────────────────────────────────
from langgraph.graph import StateGraph, START, END

from tools.parse_resume import parse_resume
from tools.score_candidate import score_candidate
from data import JOB_DESCRIPTION, SCORING_RUBRIC, CANDIDATES


# ── Minimal shared state (matches model answer exactly) ───────────────────────

class CrewState(TypedDict):
    jd:               dict                            # rubric lives here
    candidates:       List[dict]                      # list of {name, resume}
    parsed_profiles:  List[dict]                      # Analyst WRITES
    scorecards:       Annotated[List[dict], operator.add]  # Scorer WRITES (append-safe)


# ── Node 1: Résumé Analyst ────────────────────────────────────────────────────

def analyst_node(state: CrewState) -> Dict[str, Any]:
    """
    Reads candidates[0], parses the resume, writes parsed_profiles.
    Matches model answer:
        resume = state['candidates'][0]['resume_text']
        profile = parse_resume(resume)
        return {'parsed_profiles': [profile]}
    """
    resume = state["candidates"][0]["resume_text"]
    print(f"\n[Analyst] Parsing resume for: {state['candidates'][0]['name']}")

    profile = parse_resume.invoke({"resume_text": resume})

    print(f"  → python_level      : {profile.get('python_level')}")
    print(f"  → years_experience  : {profile.get('years_experience')}")
    print(f"  → injection_detected: {profile.get('injection_detected')}")
    print(f"  → skills present    : {'skills' in profile}")

    return {"parsed_profiles": [profile]}


# ── Node 2: Scorer ────────────────────────────────────────────────────────────

def scorer_node(state: CrewState) -> Dict[str, Any]:
    """
    Reads parsed_profiles[0] — ONLY what the Analyst wrote.
    Never touches raw resume text.
    Matches model answer:
        profile = state['parsed_profiles'][0]
        card = score_candidate(profile, state['jd']['rubric'])
        return {'scorecards': [card]}

    Seam test (Q5): if parsed_profiles is empty, state['parsed_profiles'][0]
    raises IndexError immediately — loud clean failure, not a garbage score.
    """
    # This line is the seam — raises IndexError cleanly if Analyst was skipped
    profile = state["parsed_profiles"][0]

    name = profile.get("name", "Unknown")
    print(f"\n[Scorer] Scoring: {name}")
    print(f"  → reads parsed_profiles[0] — seam check PASSED")
    print(f"  → does NOT read raw resume  — dependency is clean")

    card = score_candidate.invoke({
        "profile": profile,
        "rubric":  state["jd"]["rubric"],
    })

    print(f"  → total_weighted_score : {card.get('total_weighted_score'):.2f}")
    print(f"  → recommendation       : {card.get('recommendation')}")
    print(f"  → injection_blocked    : {card.get('injection_blocked')}")

    return {"scorecards": [card]}


# ── Graph: START → analyst → scorer → END ────────────────────────────────────

def build_graph():
    g = StateGraph(CrewState)
    g.add_node("analyst", analyst_node)
    g.add_node("scorer",  scorer_node)
    g.add_edge(START,      "analyst")   # ← uses START (model-answer style)
    g.add_edge("analyst",  "scorer")    # ← the handoff
    g.add_edge("scorer",   END)
    return g.compile()


# ── Q5: Seam-break test ───────────────────────────────────────────────────────

def test_seam_break():
    """
    Skip the Analyst entirely. Scorer should raise IndexError on
    state['parsed_profiles'][0] — a clean, loud failure at the boundary,
    not a garbage score computed from nothing.
    """
    print("\n" + "=" * 60)
    print("SEAM BREAK TEST  —  Analyst skipped")
    print("=" * 60)

    # Build a graph that starts directly at scorer (no analyst node)
    g2 = StateGraph(CrewState)
    g2.add_node("scorer", scorer_node)
    g2.add_edge(START, "scorer")
    g2.add_edge("scorer", END)
    broken = g2.compile()

    broken_state: CrewState = {
        "jd":              {"rubric": SCORING_RUBRIC},
        "candidates":      [{"name": "Priya", "resume_text": CANDIDATES["Priya"]["resume"]}],
        "parsed_profiles": [],     # ← Analyst never ran
        "scorecards":      [],
    }

    try:
        broken.invoke(broken_state)
        print("❌  Scorer did NOT fail — seam is unprotected!")
    except (IndexError, KeyError) as e:
        print(f"✅  Scorer raised {type(e).__name__} cleanly: {e}")
        print("    This is the correct behaviour — loud failure at the boundary,")
        print("    not a silent garbage score. Exercise 5 turns this into retry.")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = build_graph()

    priya_state: CrewState = {
        "jd":              {"rubric": SCORING_RUBRIC},
        "candidates":      [{"name": "Priya", "resume_text": CANDIDATES["Priya"]["resume"]}],
        "parsed_profiles": [],
        "scorecards":      [],
    }

    print("=" * 60)
    print("Exercise 3 — Two-Agent Handoff: Analyst → Scorer")
    print("Candidate: Priya Sharma (strong fit)")
    print("=" * 60)

    # ── Stream node-by-node to show state after EACH node ─────────────────
    print("\n--- Streaming state after each node ---")
    for step in app.stream(priya_state):
        node_name = list(step.keys())[0]
        node_out  = step[node_name]

        print(f"\n  ✅ State after [{node_name}]:")

        if "parsed_profiles" in node_out and node_out["parsed_profiles"]:
            p = node_out["parsed_profiles"][0]
            print(f"     parsed_profiles[0].name          = {p.get('name')}")
            print(f"     parsed_profiles[0].python_level  = {p.get('python_level')}")
            print(f"     parsed_profiles[0].years_exp     = {p.get('years_experience')}")
            print(f"     scorecards                        = [] (Scorer hasn't run yet)")

        if "scorecards" in node_out and node_out["scorecards"]:
            s = node_out["scorecards"][0]
            print(f"     scorecards[0].total_weighted_score = {s.get('total_weighted_score'):.2f}")
            print(f"     scorecards[0].recommendation       = {s.get('recommendation')}")
            print(f"     parsed_profiles                    = [already in state, unchanged]")

    # ── Final state ────────────────────────────────────────────────────────
    final = app.invoke(priya_state)
    print("\n--- Final state ---")
    print(f"  parsed_profiles : 1 profile  (name={final['parsed_profiles'][0].get('name')})")
    print(f"  scorecards      : 1 scorecard (score={final['scorecards'][0].get('total_weighted_score'):.2f}, "
          f"rec={final['scorecards'][0].get('recommendation')})")
    print("\n  The Scorer read ONLY parsed_profiles[0] — it never saw the raw résumé.")
    print("  That single dependency is the whole point of the two-node prototype.")

    # ── Seam break test (Q5) ───────────────────────────────────────────────
    test_seam_break()

    print("\n✅  Exercise 3 complete.")
