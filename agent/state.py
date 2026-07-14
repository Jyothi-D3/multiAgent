"""
LangGraph TypedDict state – carried across every node in the graph.
"""
from __future__ import annotations
from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # ── Inputs ────────────────────────────────────────────────────────────
    job_description: str
    rubric: Dict[str, Any]
    candidates: Dict[str, str]          # name -> raw resume text

    # ── Intermediate results ───────────────────────────────────────────────
    profiles: Dict[str, Any]            # name -> CandidateProfile dict
    scorecards: Dict[str, Any]          # name -> ScoreCard dict
    availability: Dict[str, Any]        # name -> AvailabilityResult dict
    proposals: Dict[str, Any]           # name -> InterviewProposal dict

    # ── Control flow ───────────────────────────────────────────────────────
    current_candidate: Optional[str]    # which candidate is being processed
    candidates_done: List[str]          # candidates fully processed
    step_count: int                     # guardrail: hard iteration counter
    max_steps: int                      # guardrail: cap (default 40)
    awaiting_human_approval: bool       # True when HITL gate is open
    approval_candidate: Optional[str]   # who the approval is for

    # ── Trajectory / audit ─────────────────────────────────────────────────
    trajectory: List[Dict[str, Any]]    # ordered list of thought/action/obs steps
    injection_blocked: List[str]        # candidates where injection was caught

    # ── Final output ───────────────────────────────────────────────────────
    shortlist: List[Dict[str, Any]]     # ordered ShortlistEntry dicts
    final_decision: Optional[Dict[str, Any]]
    run_id: str
    error: Optional[str]

    # ── LangChain messages (used by the ReAct node) ────────────────────────
    messages: Annotated[List[BaseMessage], add_messages]
