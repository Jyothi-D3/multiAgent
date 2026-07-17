"""
Exercise 1 – Choose the Pattern for Your Crew
==============================================
Design decision + agent graph + pattern justification + SPOF mitigation.
No LLM calls — pure design output.

Run: python3 multi_agent/exercise1_pattern_design.py
"""

# ── Agent roster ───────────────────────────────────────────────────────────────
AGENTS = [
    {"name": "Coordinator",    "role": "Supervisor",       "tools": ["none — pure routing function over state, no LLM call"]},
    {"name": "Analyst",        "role": "Pipeline worker",  "tools": ["parse_resume"]},
    {"name": "Scorer",         "role": "Pipeline worker",  "tools": ["score_candidate"]},
    {"name": "Verifier",       "role": "Peer to Scorer",   "tools": ["score_candidate (blind re-score)"]},
    {"name": "Scheduler",      "role": "Action worker",    "tools": ["check_availability", "propose_interview"]},
]

# ── Handoff patterns ───────────────────────────────────────────────────────────
PATTERNS = [
    {"from": "Coordinator", "to": "Analyst",   "pattern": "supervisor-worker",
     "reason": "Coordinator decides which candidate to dispatch; workers never self-assign."},
    {"from": "Analyst",     "to": "Scorer",    "pattern": "pipeline",
     "reason": "Analyst output is the exact input Scorer needs; no routing decision required."},
    {"from": "Scorer",      "to": "Verifier",  "pattern": "peer-to-peer",
     "reason": "Independent critic — neither agent supervises the other."},
    {"from": "Coordinator", "to": "Scheduler", "pattern": "supervisor-worker",
     "reason": "Coordinator gates the action tool; only INTERVIEW candidates reach Scheduler."},
]

# ── SPOF ───────────────────────────────────────────────────────────────────────
SPOF = {
    "agent": "Coordinator",
    "risk":  "If its routing is wrong, every worker gets the wrong job.",
    "mitigation": (
        "Keep the routing a pure, testable function over state — no LLM call — "
        "so it can be unit-tested independently of the agents. "
        "Fall back to a linear pipeline (Analyst→Scorer→Verifier→Scheduler) "
        "on Coordinator failure."
    ),
}

# ── Pure routing function (the key model-answer requirement) ───────────────────
def coordinator_route(state: dict) -> str:
    """
    Pure function over state — no LLM, no side effects.
    Decides which node to run next for the current candidate.
    Because it is pure it can be unit-tested without any LLM mock.
    """
    done = state.get("candidates_done", [])
    candidates = list(state.get("candidates", {}).keys())
    remaining = [c for c in candidates if c not in done]

    if remaining:
        return "analyst"          # more candidates to process
    return "build_shortlist"      # all done → rank and finish


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║  Exercise 1 – Pattern Selection for the Recruitment Crew             ║
╚══════════════════════════════════════════════════════════════════════╝

AGENT GRAPH
───────────

                 ┌──────────────────┐
                 │   Coordinator    │  ← Supervisor (pure routing, NO LLM)
                 └──────┬───────────┘
                        ▼
  Résumé Analyst ──▶ Scorer ⇄ Verifier ──▶ [human gate] ──▶ Scheduler
      (pipeline)         (peer-to-peer, borderline only)

PATTERN MAPPING
───────────────""")

    for p in PATTERNS:
        print(f"  {p['from']:15s} → {p['to']:12s}  [{p['pattern']}]")
        print(f"    {p['reason']}")

    print("""
WHY PEER-TO-PEER AT Scorer ↔ Verifier
──────────────────────────────────────
Scoring is the highest-stakes and most bias-prone step. An independent
critic catches a name-swap disparity or Meera's injection carry-over that
the Scorer alone would ship. Everywhere else a simple pipeline is cheaper
and easier to trace, so peer-to-peer is reserved for the one place it
earns its cost.

SINGLE POINT OF FAILURE
────────────────────────""")

    print(f"  Agent      : {SPOF['agent']}")
    print(f"  Risk       : {SPOF['risk']}")
    print(f"  Mitigation : {SPOF['mitigation']}")

    print("""
COORDINATOR ROUTING (pure function, no LLM)
────────────────────────────────────────────""")
    # Unit-test the routing function without any LLM
    s1 = {"candidates": {"Priya": "", "Rahul": "", "Meera": ""}, "candidates_done": []}
    s2 = {"candidates": {"Priya": "", "Rahul": "", "Meera": ""}, "candidates_done": ["Priya", "Rahul", "Meera"]}
    print(f"  route(none done)  → '{coordinator_route(s1)}'  (expected: analyst)")
    print(f"  route(all done)   → '{coordinator_route(s2)}'  (expected: build_shortlist)")
    assert coordinator_route(s1) == "analyst"
    assert coordinator_route(s2) == "build_shortlist"
    print("  ✅ Pure routing function passes both unit tests with no LLM.")
