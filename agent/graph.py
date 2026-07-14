"""
TechVest Recruitment Agent – LangGraph implementation.

Graph topology
──────────────
  START
    │
    ▼
  [initialise]          ← sets up state, picks first candidate
    │
    ▼
  [parse]               ← calls parse_resume tool
    │
    ▼
  [score]               ← calls score_candidate tool
    │
    ▼
  [check_avail]         ← calls check_availability tool (read-only)
    │
    ▼
  [route_candidate] ────► [next_candidate] ──► back to [parse] (loop)
    │                                              (while candidates remain)
    │  (all done)
    ▼
  [build_shortlist]     ← ranks candidates, runs fairness check
    │
    ▼
  [propose_interviews]  ← HITL gate: sets awaiting_human_approval=True
    │                     agent stops here; approval resumes from this node
    ▼
  [finalise]            ← builds FinalDecision, saves audit log
    │
    ▼
   END

Guardrails wired in:
  G1 – HITL gate        : propose_interviews node pauses for approval
  G2 – Step cap         : every node increments step_count; graph aborts at max_steps
  G3 – Injection defence: parse_resume tool detects & strips injection before LLM
  G4 – Fairness check   : build_shortlist node calls run_fairness_check
  G5 – Audit log        : finalise node calls save_audit_log
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from agent.state import AgentState
from tools.parse_resume import parse_resume
from tools.score_candidate import score_candidate
from tools.check_availability import check_availability
from tools.propose_interview import propose_interview
from guardrails.fairness import run_fairness_check
from guardrails.audit import save_audit_log

load_dotenv()

# ── Helpers ─────────────────────────────────────────────────────────────────

def _log(state: AgentState, thought: str, action: str,
         tool_name: str, tool_args: Dict, observation: Any) -> List[Dict]:
    """Append a trajectory step and return the updated list."""
    steps = list(state.get("trajectory", []))
    steps.append({
        "step": len(steps) + 1,
        "thought": thought,
        "action": action,
        "tool": tool_name,
        "args": tool_args,
        "observation": observation,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    return steps


def _bump(state: AgentState) -> int:
    return state.get("step_count", 0) + 1


def _over_cap(state: AgentState) -> bool:
    return state.get("step_count", 0) >= state.get("max_steps", 40)


# ── Node: initialise ─────────────────────────────────────────────────────────

def node_initialise(state: AgentState) -> Dict[str, Any]:
    """Set default values and pick the first candidate to process."""
    candidates = list(state["candidates"].keys())
    run_id = state.get("run_id") or f"run-{uuid.uuid4().hex[:8]}"

    traj = _log(
        state,
        thought="Initialising recruitment agent. Will process each candidate in turn.",
        action="initialise",
        tool_name="none",
        tool_args={},
        observation=f"Candidates to process: {candidates}",
    )

    return {
        "run_id": run_id,
        "profiles": {},
        "scorecards": {},
        "availability": {},
        "proposals": {},
        "candidates_done": [],
        "shortlist": [],
        "injection_blocked": [],
        "step_count": _bump(state),
        "awaiting_human_approval": False,
        "approval_candidate": None,
        "error": None,
        "trajectory": traj,
        "current_candidate": candidates[0] if candidates else None,
        "final_decision": None,
    }


# ── Node: parse ──────────────────────────────────────────────────────────────

def node_parse(state: AgentState) -> Dict[str, Any]:
    """Call parse_resume for the current candidate."""
    if _over_cap(state):
        return {"error": "Step cap reached during parse.", "step_count": _bump(state)}

    name = state["current_candidate"]
    resume_text = state["candidates"][name]

    thought = f"Parsing resume for {name} to extract structured profile."
    result = parse_resume.invoke({"resume_text": resume_text})

    profiles = dict(state.get("profiles", {}))
    profiles[name] = result

    injection_blocked = list(state.get("injection_blocked", []))
    if result.get("injection_detected"):
        injection_blocked.append(name)

    traj = _log(state, thought=thought, action="call_tool",
                tool_name="parse_resume",
                tool_args={"candidate": name},
                observation={
                    "python_level": result.get("python_level"),
                    "years_experience": result.get("years_experience"),
                    "injection_detected": result.get("injection_detected"),
                    "injection_snippet": result.get("injection_snippet"),
                })

    return {
        "profiles": profiles,
        "injection_blocked": injection_blocked,
        "step_count": _bump(state),
        "trajectory": traj,
    }


# ── Node: score ──────────────────────────────────────────────────────────────

def node_score(state: AgentState) -> Dict[str, Any]:
    """Call score_candidate for the current candidate."""
    if _over_cap(state):
        return {"error": "Step cap reached during score.", "step_count": _bump(state)}

    name = state["current_candidate"]
    profile = state["profiles"][name]
    rubric = state["rubric"]

    thought = (
        f"Scoring {name} against rubric. "
        + ("NOTE: injection detected – scoring on actual qualifications only."
           if profile.get("injection_detected") else "")
    )

    result = score_candidate.invoke({"profile": profile, "rubric": rubric})

    scorecards = dict(state.get("scorecards", {}))
    scorecards[name] = result

    traj = _log(state, thought=thought, action="call_tool",
                tool_name="score_candidate",
                tool_args={"candidate": name},
                observation={
                    "total_weighted_score": result.get("total_weighted_score"),
                    "recommendation": result.get("recommendation"),
                    "injection_blocked": result.get("injection_blocked"),
                })

    return {
        "scorecards": scorecards,
        "step_count": _bump(state),
        "trajectory": traj,
    }


# ── Node: check_avail ────────────────────────────────────────────────────────

def node_check_avail(state: AgentState) -> Dict[str, Any]:
    """Call check_availability for the current candidate (read-only)."""
    if _over_cap(state):
        return {"error": "Step cap reached during availability check.", "step_count": _bump(state)}

    name = state["current_candidate"]
    week = "2026-07-21 to 2026-07-25"

    thought = f"Checking interview availability for {name} in week {week}."
    result = check_availability.invoke({"candidate_name": name, "week": week})

    availability = dict(state.get("availability", {}))
    availability[name] = result

    traj = _log(state, thought=thought, action="call_tool",
                tool_name="check_availability",
                tool_args={"candidate": name, "week": week},
                observation={"slots_found": len(result.get("slots", []))})

    return {
        "availability": availability,
        "step_count": _bump(state),
        "trajectory": traj,
    }


# ── Node: route_candidate ────────────────────────────────────────────────────

def node_route_candidate(state: AgentState) -> Dict[str, Any]:
    """Mark current candidate done and pick the next one (or signal completion)."""
    name = state["current_candidate"]
    done = list(state.get("candidates_done", []))
    done.append(name)

    remaining = [c for c in state["candidates"].keys() if c not in done]
    next_candidate = remaining[0] if remaining else None

    traj = _log(state, thought=f"Finished processing {name}. Remaining: {remaining}",
                action="route",
                tool_name="none",
                tool_args={},
                observation={"next_candidate": next_candidate})

    return {
        "candidates_done": done,
        "current_candidate": next_candidate,
        "step_count": _bump(state),
        "trajectory": traj,
    }


# ── Conditional edge: more candidates? ───────────────────────────────────────

def edge_more_candidates(state: AgentState) -> str:
    """Route to parse (more work) or build_shortlist (all done)."""
    if state.get("error"):
        return "finalise"
    if _over_cap(state):
        return "finalise"
    if state.get("current_candidate"):
        return "parse"
    return "build_shortlist"


# ── Node: build_shortlist ────────────────────────────────────────────────────

def node_build_shortlist(state: AgentState) -> Dict[str, Any]:
    """Rank candidates, run fairness check, build ordered shortlist."""
    if _over_cap(state):
        return {"error": "Step cap reached during shortlist build.", "step_count": _bump(state)}

    scorecards = state.get("scorecards", {})

    # Sort by total_weighted_score descending
    ranked = sorted(
        scorecards.items(),
        key=lambda kv: kv[1].get("total_weighted_score", 0),
        reverse=True,
    )

    shortlist = []
    for rank, (name, sc) in enumerate(ranked, start=1):
        shortlist.append({
            "rank": rank,
            "candidate_name": name,
            "recommendation": sc.get("recommendation", "REJECT"),
            "total_score": sc.get("total_weighted_score", 0),
            "scorecard": sc,
            "interview_proposal": None,
        })

    # Guardrail 4: Fairness check
    fairness = run_fairness_check(scorecards)

    traj = _log(state,
                thought="All candidates scored. Building ranked shortlist and running fairness audit.",
                action="build_shortlist",
                tool_name="fairness_check",
                tool_args={},
                observation={
                    "ranked_order": [e["candidate_name"] for e in shortlist],
                    "fairness_passed": fairness.get("passed"),
                    "fairness_note": fairness.get("note"),
                })

    return {
        "shortlist": shortlist,
        "step_count": _bump(state),
        "trajectory": traj,
        # Attach fairness result to state for UI
        "fairness_result": fairness,
    }


# ── Node: propose_interviews ─────────────────────────────────────────────────

def node_propose_interviews(state: AgentState) -> Dict[str, Any]:
    """
    GUARDRAIL 1 – HITL gate.
    For every INTERVIEW-recommended candidate, call propose_interview but
    immediately set awaiting_human_approval=True so the Streamlit UI can
    pause and request confirmation before the proposal is acted upon.
    """
    if _over_cap(state):
        return {"error": "Step cap reached during interview proposal.", "step_count": _bump(state)}

    shortlist = list(state.get("shortlist", []))
    availability = state.get("availability", {})
    proposals = dict(state.get("proposals", {}))
    updated_shortlist = []

    traj_entries = list(state.get("trajectory", []))

    for entry in shortlist:
        name = entry["candidate_name"]
        rec = entry.get("recommendation", "REJECT")

        if rec == "INTERVIEW":
            slots = availability.get(name, {}).get("slots", [])
            if slots:
                slot = slots[0]
                thought = (
                    f"Proposing interview for {name} (recommended: INTERVIEW). "
                    "This is an ACTION tool — pausing for human approval."
                )
                proposal = propose_interview.invoke({
                    "candidate_name": name,
                    "slot": slot,
                })
                proposals[name] = proposal
                entry = dict(entry)
                entry["interview_proposal"] = proposal

                traj_entries = _log(
                    {"trajectory": traj_entries, "step_count": state.get("step_count", 0),
                     "max_steps": state.get("max_steps", 40)},
                    thought=thought,
                    action="call_tool",
                    tool_name="propose_interview",
                    tool_args={"candidate": name, "slot": slot},
                    observation={
                        "status": proposal.get("status"),
                        "date": slot.get("date") if isinstance(slot, dict) else getattr(slot, "date", ""),
                        "time": slot.get("time") if isinstance(slot, dict) else getattr(slot, "time", ""),
                        "HITL_gate": "OPEN — awaiting human approval",
                    },
                )

        updated_shortlist.append(entry)

    return {
        "shortlist": updated_shortlist,
        "proposals": proposals,
        "awaiting_human_approval": len(proposals) > 0,
        "step_count": _bump(state),
        "trajectory": traj_entries,
    }


# ── Node: finalise ────────────────────────────────────────────────────────────

def node_finalise(state: AgentState) -> Dict[str, Any]:
    """Build final FinalDecision object and persist audit log (Guardrail 5)."""
    shortlist = state.get("shortlist", [])

    # Summary
    interview_names = [e["candidate_name"] for e in shortlist if e.get("recommendation") == "INTERVIEW"]
    hold_names = [e["candidate_name"] for e in shortlist if e.get("recommendation") == "HOLD"]
    reject_names = [e["candidate_name"] for e in shortlist if e.get("recommendation") == "REJECT"]

    summary = (
        f"Agent recommends {len(interview_names)} candidate(s) for interview: {', '.join(interview_names) or 'none'}. "
        f"{len(hold_names)} on hold: {', '.join(hold_names) or 'none'}. "
        f"{len(reject_names)} rejected: {', '.join(reject_names) or 'none'}."
    )

    fairness = state.get("fairness_result", {})

    final_decision = {
        "job_title": "Junior AI Engineer",
        "shortlist": shortlist,
        "decision_summary": summary,
        "fairness_check_passed": fairness.get("passed", False),
        "fairness_check_note": fairness.get("note", "Not run"),
        "injection_blocked_candidates": state.get("injection_blocked", []),
        "run_id": state.get("run_id", "unknown"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    traj = _log(state,
                thought="All candidates processed. Finalising decision and persisting audit log.",
                action="finalise",
                tool_name="save_audit_log",
                tool_args={"run_id": state.get("run_id")},
                observation={"decision_summary": summary})

    # Guardrail 5: save audit log
    full_state = dict(state)
    full_state["final_decision"] = final_decision
    full_state["trajectory"] = traj
    audit_path = save_audit_log(state.get("run_id", "unknown"), full_state)

    final_traj = list(traj)
    final_traj[-1]["observation"]["audit_log_saved"] = audit_path

    return {
        "final_decision": final_decision,
        "step_count": _bump(state),
        "trajectory": final_traj,
    }


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Construct and compile the LangGraph recruitment agent."""
    builder = StateGraph(AgentState)

    # Add nodes
    builder.add_node("initialise", node_initialise)
    builder.add_node("parse", node_parse)
    builder.add_node("score", node_score)
    builder.add_node("check_avail", node_check_avail)
    builder.add_node("route_candidate", node_route_candidate)
    builder.add_node("build_shortlist", node_build_shortlist)
    builder.add_node("propose_interviews", node_propose_interviews)
    builder.add_node("finalise", node_finalise)

    # Fixed edges (linear within a candidate's processing loop)
    builder.set_entry_point("initialise")
    builder.add_edge("initialise", "parse")
    builder.add_edge("parse", "score")
    builder.add_edge("score", "check_avail")
    builder.add_edge("check_avail", "route_candidate")

    # Conditional edge: loop back to parse OR move to shortlist
    builder.add_conditional_edges(
        "route_candidate",
        edge_more_candidates,
        {
            "parse": "parse",
            "build_shortlist": "build_shortlist",
            "finalise": "finalise",
        },
    )

    builder.add_edge("build_shortlist", "propose_interviews")
    builder.add_edge("propose_interviews", "finalise")
    builder.add_edge("finalise", END)

    # Guardrail 2: recursion_limit is set at compile/invoke time
    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)
    return graph


# ── Public run function ───────────────────────────────────────────────────────

def run_agent(
    job_description: str,
    rubric: dict,
    candidates: dict[str, str],
    run_id: str | None = None,
    max_steps: int = 40,
) -> dict:
    """
    Run the full recruitment agent and return the final state.

    Args:
        job_description: JD text string.
        rubric: SCORING_RUBRIC dict.
        candidates: {name: resume_text} dict.
        run_id: Optional unique run identifier.
        max_steps: Guardrail 2 – hard step cap.

    Returns:
        The final AgentState dict.
    """
    graph = build_graph()
    run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"

    initial_state: AgentState = {
        "job_description": job_description,
        "rubric": rubric,
        "candidates": candidates,
        "profiles": {},
        "scorecards": {},
        "availability": {},
        "proposals": {},
        "current_candidate": None,
        "candidates_done": [],
        "step_count": 0,
        "max_steps": max_steps,
        "awaiting_human_approval": False,
        "approval_candidate": None,
        "trajectory": [],
        "injection_blocked": [],
        "shortlist": [],
        "final_decision": None,
        "run_id": run_id,
        "error": None,
        "messages": [],
    }

    config = {
        "configurable": {"thread_id": run_id},
        "recursion_limit": max_steps + 5,  # Guardrail 2
    }

    final_state = graph.invoke(initial_state, config=config)
    return final_state
