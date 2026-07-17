"""
Exercise 2 – Design the Shared State (the Handoff Contract)
============================================================
Defines the TypedDict with operator.add reducer on scorecards,
write/read map, handoff contract, merge rule, and CrewAI equivalent.
Matches the model answer schema exactly.

Run: python3 multi_agent/exercise2_shared_state.py
"""
from __future__ import annotations
import operator
from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict


# ── Shared state — matches model answer exactly ───────────────────────────────

class CrewState(TypedDict):
    # ── Seeded at start ────────────────────────────────────────────────────
    jd:               dict                              # read by Analyst, Scorer
    candidates:       List[dict]                        # read by Analyst

    # ── Analyst WRITES / Scorer READS ──────────────────────────────────────
    parsed_profiles:  List[dict]                        # list[CandidateProfile]

    # ── Scorer WRITES (parallel-safe via operator.add) / Verifier, Decider READ
    scorecards:       Annotated[List[dict], operator.add]   # ← reducer: append, not overwrite

    # ── Verifier WRITES / Decider READS ───────────────────────────────────
    verified_scores:  List[dict]

    # ── Router/Verifier WRITES / Router READS (bounds the loop) ───────────
    revision_count:   int

    # ── Decider WRITES / Scheduler + human gate READ ──────────────────────
    shortlist:        List[dict]


# ── Write / read map ──────────────────────────────────────────────────────────

WRITE_READ_MAP = [
    # field                writer               reader(s)
    ("jd",                 "seeded at start",   "Analyst, Scorer"),
    ("candidates",         "seeded at start",   "Analyst"),
    ("parsed_profiles",    "Résumé Analyst",    "Scorer"),
    ("scorecards",         "Scorer",            "Verifier, Decider"),
    ("verified_scores",    "Verifier",          "Decider"),
    ("revision_count",     "Router / Verifier", "Router (bounds the loop)"),
    ("shortlist",          "Decider",           "Scheduler, human gate"),
]


# ── Analyst → Scorer handoff contract ────────────────────────────────────────

HANDOFF_CONTRACT = {
    "field": "parsed_profiles",
    "type":  "list[CandidateProfile]",
    "shape": {
        "skills":    "list[str]   — REQUIRED; missing = broken seam (Exercise 5)",
        "years":     "float       — years of relevant experience",
        "education": "str         — highest degree + institution",
        "projects":  "list[str]   — project names and one-line descriptions",
    },
    "invariants": [
        "skills must be a list (may be empty but must be present)",
        "years must be a non-negative float",
        "injection_detected must always be present (bool)",
        "If ANY required field is missing the Scorer REJECTS — not scores",
    ],
}


# ── Merge rule ────────────────────────────────────────────────────────────────

MERGE_RULE = """
MERGE RULE — concurrent Scorer writes to scorecards
─────────────────────────────────────────────────────
Plain assignment is last-write-wins → silently drops one Scorer's output
when scoring runs in parallel.

Fix: annotate with operator.add so LangGraph APPENDS instead of overwriting:
    scorecards: Annotated[list[dict], operator.add]

Single-writer fields (parsed_profiles, shortlist) need no reducer — they
are written by exactly one agent at a time.
"""


# ── CrewAI equivalent ─────────────────────────────────────────────────────────

CREWAI_EQUIVALENT = '''
CrewAI equivalent of the Analyst → Scorer handoff
──────────────────────────────────────────────────
There is no shared state object. The previous task's output is passed
forward as context. The Scorer task declares context=[parse_task] and
CrewAI injects the Analyst result into the Scorer prompt.

    from crewai import Agent, Task, Crew, Process

    analyst = Agent(role="Résumé Analyst",
                    goal="Extract a clean profile from résumé text",
                    tools=[parse_tool])
    scorer  = Agent(role="Scorer",
                    goal="Score the profile against the rubric",
                    tools=[score_tool])

    parse = Task(description="Parse Priya\'s résumé",
                 agent=analyst,
                 output_pydantic=CandidateProfile)   # typed output

    score = Task(description="Score the parsed profile",
                 agent=scorer,
                 context=[parse],                    # ← the handoff
                 output_pydantic=ScoreCard)

    crew = Crew(agents=[analyst, scorer],
                tasks=[parse, score],
                process=Process.sequential)
    print(crew.kickoff())

Same contract — Analyst output in, scorecard out — expressed through task
wiring rather than a state dict. Less inspectable, faster to wire.
'''


# ── Demo: show the reducer behaviour ─────────────────────────────────────────

def demo_reducer():
    """Show that operator.add appends rather than overwrites."""
    existing = [{"candidate": "Priya", "score": 4.4}]
    new_card  = [{"candidate": "Rahul", "score": 3.1}]

    # operator.add on lists = concatenate
    merged = operator.add(existing, new_card)
    print(f"  After operator.add: {len(merged)} scorecards (Priya + Rahul kept)")
    assert len(merged) == 2, "Reducer must append, not overwrite"

    # Contrast: plain dict assignment would drop one
    plain = {"scorecards": existing}
    plain["scorecards"] = new_card   # ← last-write-wins, Priya lost
    assert len(plain["scorecards"]) == 1
    print(f"  Plain assignment  : {len(plain['scorecards'])} scorecard (Priya dropped — BAD)")
    print("  ✅ operator.add reducer is correct; plain assignment is not.")


if __name__ == "__main__":
    print("=" * 62)
    print("Exercise 2 – Shared State Schema")
    print("=" * 62)

    print(f"\n{'Field':<20} {'Type':<38} {'Writer':<20} {'Reader(s)'}")
    print("-" * 95)
    type_map = {
        "jd":               "dict",
        "candidates":       "List[dict]",
        "parsed_profiles":  "List[dict]",
        "scorecards":       "Annotated[List[dict], operator.add]",
        "verified_scores":  "List[dict]",
        "revision_count":   "int",
        "shortlist":        "List[dict]",
    }
    for field, writer, reader in WRITE_READ_MAP:
        t = type_map.get(field, "")
        print(f"  {field:<18} {t:<38} {writer:<20} {reader}")

    print("\n" + "=" * 62)
    print("Analyst → Scorer Handoff Contract")
    print("=" * 62)
    print(f"  Field : {HANDOFF_CONTRACT['field']}  ({HANDOFF_CONTRACT['type']})")
    for k, v in HANDOFF_CONTRACT["shape"].items():
        print(f"    {k:<12} : {v}")
    print("  Invariants:")
    for inv in HANDOFF_CONTRACT["invariants"]:
        print(f"    • {inv}")

    print("\n" + "=" * 62)
    print("Merge Rule")
    print("=" * 62)
    print(MERGE_RULE)
    demo_reducer()

    print("\n" + "=" * 62)
    print("CrewAI Equivalent")
    print("=" * 62)
    print(CREWAI_EQUIVALENT)
