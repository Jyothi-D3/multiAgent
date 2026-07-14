"""
Tool 4 – propose_interview  (ACTION tool – REQUIRES human approval)
Creates an interview proposal for a shortlisted candidate.
This tool NEVER fires autonomously – the agent always pauses for human approval first.
"""
from __future__ import annotations
from datetime import datetime, timezone
from langchain_core.tools import tool
from tools.models import InterviewProposal, InterviewSlot


@tool
def propose_interview(candidate_name: str, slot: dict) -> dict:
    """
    Propose an interview slot for a shortlisted candidate.
    WARNING: This is an action tool. It must only be called after explicit human approval.

    Args:
        candidate_name: Full name of the candidate.
        slot: A dict matching the InterviewSlot schema.

    Returns:
        A dict matching the InterviewProposal schema with status PENDING_APPROVAL.
    """
    slot_obj = InterviewSlot(**slot)
    proposal = InterviewProposal(
        candidate_name=candidate_name,
        slot=slot_obj,
        status="PENDING_APPROVAL",
        proposed_at=datetime.now(timezone.utc).isoformat(),
    )
    return proposal.model_dump()
