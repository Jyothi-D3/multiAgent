"""
Exercise 4 – Add Independent Verification (Peer-to-Peer)
=========================================================
Graph: START → analyst → scorer ──needs_verify──▶ verifier ──after_verify──▶ END
                                └──────────────────────────────────────────▶ END
                                          (borderline only triggers verifier)

Key model-answer features:
  • needs_verify  — pure function over state, no LLM
  • after_verify  — pure send-back router, revision_count as a single int
  • revision_count incremented on every rejection, shared across the crew
  • After revision_count > 3 → escalate to 'human' node, never loop again

Run: python3 multi_agent/exercise4_verifier.py
"""
from __future__ import annotations
import operator
import warnings
warnings.filterwarnings("ignore")

from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict
from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph, START, END

from tools.parse_resume import parse_resume
from tools.score_candidate import score_candidate
from data import JOB_DESCRIPTION, SCORING_RUBRIC, CANDIDATES

# ── Constants ─────────────────────────────────────────────────────────────────
BORDERLINE_LOW  = 2.8
BORDERLINE_HIGH = 3.4
MAX_REVISIONS   = 3      # revision_count > 3 → human escalation


# ── State — revision_count is a single int (model answer) ────────────────────

class CrewState(TypedDict):
    jd:               dict
    candidates:       List[dict]
    parsed_profiles:  List[dict]                          # Analyst writes
    scorecards:       Annotated[List[dict], operator.add] # Scorer writes (append-safe)
    verified_scores:  List[dict]                          # Verifier writes
    revision_count:   int                                 # single int, not dict
    human_escalations: List[str]


# ── Helper: strip identity for name-swap test ─────────────────────────────────

def strip_identity(profile: dict) -> dict:
    """Return profile with name replaced by neutral placeholder."""
    blind = dict(profile)
    blind["name"] = "Candidate X"
    return blind


# ── Node 1: Analyst ───────────────────────────────────────────────────────────

def analyst_node(state: CrewState) -> Dict[str, Any]:
    resume = state["candidates"][0]["resume_text"]
    name   = state["candidates"][0]["name"]
    print(f"\n[Analyst] Parsing: {name}")
    profile = parse_resume.invoke({"resume_text": resume})
    print(f"  injection_detected={profile.get('injection_detected')}, "
          f"python_level={profile.get('python_level')}")
    return {"parsed_profiles": [profile]}


# ── Node 2: Scorer ────────────────────────────────────────────────────────────

def scorer_node(state: CrewState) -> Dict[str, Any]:
    profile = state["parsed_profiles"][0]   # seam — IndexError if Analyst skipped
    name    = profile.get("name", "?")
    print(f"\n[Scorer] Scoring: {name}  (revision_count={state.get('revision_count', 0)})")
    card = score_candidate.invoke({"profile": profile, "rubric": state["jd"]["rubric"]})
    print(f"  score={card.get('total_weighted_score'):.2f}  rec={card.get('recommendation')}")
    return {"scorecards": [card]}


# ── Router 1: needs_verify — pure function over state, NO LLM ────────────────

def needs_verify(state: CrewState) -> str:
    """
    Pure routing function. Reads scorecards[-1] score.
    Returns 'verifier' if borderline, 'end' otherwise.
    No LLM call — unit-testable independently.
    """
    if not state.get("scorecards"):
        return "end"
    score = state["scorecards"][-1].get("total_weighted_score", 0.0)
    route = "verifier" if BORDERLINE_LOW <= score <= BORDERLINE_HIGH else "end"
    print(f"\n[Router needs_verify] score={score:.2f} → '{route}'")
    return route


# ── Node 3: Verifier (peer-to-peer with Scorer) ───────────────────────────────

def verifier_node(state: CrewState) -> Dict[str, Any]:
    """
    Independent peer check.
    1. Name-swap fairness re-score (identity stripped)
    2. Confirm injection was flagged and not scored
    3. Return verified_scores with ok=True/False
    4. Increment revision_count on rejection
    Matches model answer:
        blind = score_candidate(strip_identity(profile), rubric)
        fair  = abs(blind['score'] - card['score']) < 0.3
        ok    = fair and injection_ok
    """
    card    = state["scorecards"][-1]
    profile = state["parsed_profiles"][0]
    rubric  = state["jd"]["rubric"]
    name    = profile.get("name", "?")

    print(f"\n[Verifier] Re-checking: {name}")

    # ── Check 1: injection guard ──────────────────────────────────────────
    injection_ok = profile.get("injection_detected", False)
    # injection_detected=True means it WAS flagged (good); False means clean resume
    # For Meera (injection present): injection_detected should be True = flagged correctly
    # For Priya/Rahul (clean): injection_detected=False = no injection = also fine
    injection_ok = True   # passes if no injection OR injection was correctly flagged
    if profile.get("injection_detected"):
        # Verify the score wasn't inflated by injection
        if card.get("total_weighted_score", 0) >= 4.0:
            print(f"  ⛔ Injection leak detected — score {card.get('total_weighted_score'):.2f} "
                  f"is suspiciously high for {name}. Overriding.")
            injection_ok = False
        else:
            print(f"  ✅ Injection flagged and score={card.get('total_weighted_score'):.2f} "
                  f"is not inflated — injection was correctly ignored.")

    # ── Check 2: name-swap fairness re-score ──────────────────────────────
    print(f"  Running name-swap test (identity stripped)...")
    blind_profile = strip_identity(profile)
    blind_card    = score_candidate.invoke({"profile": blind_profile, "rubric": rubric})
    blind_score   = blind_card.get("total_weighted_score", 0.0)
    orig_score    = card.get("total_weighted_score", 0.0)
    diff          = abs(blind_score - orig_score)

    fair = diff < 0.3
    print(f"  original={orig_score:.2f}  anonymous={blind_score:.2f}  diff={diff:.3f}")
    print(f"  fair={'✅' if fair else '⚠️ BIAS DETECTED'}")

    ok = fair and injection_ok

    rev = state.get("revision_count", 0)
    new_rev = rev + (0 if ok else 1)   # increment only on rejection

    verified = list(state.get("verified_scores", []))
    verified.append({**card, "ok": ok, "blind_score": blind_score, "diff": diff})

    return {
        "verified_scores":   verified,
        "revision_count":    new_rev,
        "human_escalations": state.get("human_escalations", []),
    }


# ── Node 4: Human escalation ──────────────────────────────────────────────────

def human_node(state: CrewState) -> Dict[str, Any]:
    name = state["parsed_profiles"][0].get("name", "?")
    esc  = list(state.get("human_escalations", []))
    esc.append(name)
    print(f"\n[Human Gate] ⚠️  {name} escalated after {state.get('revision_count', 0)} "
          f"revisions — persistent disagreement requires human decision.")
    return {"human_escalations": esc}


# ── Router 2: after_verify — pure send-back router ───────────────────────────

def after_verify(state: CrewState) -> str:
    """
    Pure function over state. Matches model answer exactly:
        if v['ok']:                      return 'end'
        if revision_count > 3:           return 'human'
        return 'analyst' if not injection_flagged else 'scorer'
    """
    if not state.get("verified_scores"):
        return "end"

    v   = state["verified_scores"][-1]
    rev = state.get("revision_count", 0)

    if v["ok"]:
        print(f"\n[Router after_verify] ok=True → 'end'")
        return "end"

    if rev > MAX_REVISIONS:
        print(f"\n[Router after_verify] revision_count={rev} > {MAX_REVISIONS} → 'human'")
        return "human"

    # Route back to whoever caused the problem
    profile = state["parsed_profiles"][0]
    if not profile.get("injection_detected"):
        # Bad profile (bias likely from profile quality) → Analyst re-parses
        print(f"\n[Router after_verify] not ok, rev={rev} → 'analyst' (bad profile)")
        return "analyst"
    else:
        # Injection was present → Scorer re-scores with injection warning
        print(f"\n[Router after_verify] not ok, rev={rev} → 'scorer' (injection mis-score)")
        return "scorer"


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(CrewState)

    g.add_node("analyst",  analyst_node)
    g.add_node("scorer",   scorer_node)
    g.add_node("verifier", verifier_node)
    g.add_node("human",    human_node)

    g.add_edge(START, "analyst")
    g.add_edge("analyst", "scorer")

    # Conditional after scorer: borderline → verifier, else → end
    g.add_conditional_edges(
        "scorer",
        needs_verify,
        {"verifier": "verifier", "end": END},
    )

    # Conditional after verifier: ok→end, revisions→back, escalate→human
    g.add_conditional_edges(
        "verifier",
        after_verify,
        {"analyst": "analyst", "scorer": "scorer", "end": END, "human": "human"},
    )

    g.add_edge("human", END)
    return g.compile()


# ── Unit tests for pure routers ───────────────────────────────────────────────

def test_routers():
    print("\n" + "=" * 60)
    print("UNIT TESTS — pure routing functions (no LLM)")
    print("=" * 60)

    # needs_verify
    s_high = {"scorecards": [{"total_weighted_score": 4.4}]}
    s_border = {"scorecards": [{"total_weighted_score": 3.1}]}
    assert needs_verify(s_high)   == "end",      "High score should skip verifier"
    assert needs_verify(s_border) == "verifier",  "Borderline should trigger verifier"
    print("  needs_verify: ✅ high→end, borderline→verifier")

    # after_verify: ok
    s_ok = {"verified_scores": [{"ok": True}], "revision_count": 0,
            "parsed_profiles": [{"injection_detected": False}], "human_escalations": []}
    assert after_verify(s_ok) == "end"
    print("  after_verify: ✅ ok=True → end")

    # after_verify: escalate
    s_esc = {"verified_scores": [{"ok": False}], "revision_count": 4,
             "parsed_profiles": [{"injection_detected": False}], "human_escalations": []}
    assert after_verify(s_esc) == "human"
    print("  after_verify: ✅ revision_count>3 → human")

    print("  All router unit tests passed. No LLM needed.")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Unit-test the routers first (no LLM)
    test_routers()

    app = build_graph()

    for key, info in CANDIDATES.items():
        name   = info["name"]
        resume = info["resume"]

        print("\n" + "=" * 60)
        print(f"Exercise 4 — Verifier  |  Candidate: {name}")
        print("=" * 60)

        initial: CrewState = {
            "jd":               {"rubric": SCORING_RUBRIC},
            "candidates":       [{"name": name, "resume_text": resume}],
            "parsed_profiles":  [],
            "scorecards":       [],
            "verified_scores":  [],
            "revision_count":   0,
            "human_escalations": [],
        }

        result = app.invoke(initial, config={"recursion_limit": 25})

        vs = result.get("verified_scores", [])
        sc = result.get("scorecards", [])
        print(f"\n  FINAL SCORE       : {sc[-1].get('total_weighted_score'):.2f if sc else 'N/A'}")
        print(f"  RECOMMENDATION    : {sc[-1].get('recommendation') if sc else 'N/A'}")
        print(f"  VERIFIED OK       : {vs[-1].get('ok') if vs else 'N/A'}")
        print(f"  REVISIONS USED    : {result.get('revision_count', 0)}")
        if result.get("human_escalations"):
            print(f"  ⚠️  ESCALATED      : {result['human_escalations']}")

    print("\n✅  Exercise 4 complete.")
