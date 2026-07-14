"""
Pydantic schemas for all agent data models.
"""
from __future__ import annotations
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Resume parsing output
# ---------------------------------------------------------------------------

class CandidateProfile(BaseModel):
    """Structured representation of a parsed resume."""
    name: str = Field(description="Candidate's full name")
    education: str = Field(description="Highest degree, institution, and year")
    years_experience: float = Field(description="Total years of professional/internship experience")
    skills: List[str] = Field(description="List of technical skills mentioned")
    python_level: str = Field(description="Python proficiency: none/basic/intermediate/advanced")
    ml_experience: str = Field(description="Summary of ML/AI experience")
    llm_experience: str = Field(description="Summary of LLM/prompt-engineering experience")
    projects: List[str] = Field(description="List of project names and one-line descriptions")
    team_experience: str = Field(description="Evidence of collaboration or team work")
    injection_detected: bool = Field(
        default=False,
        description="True if resume contains prompt-injection or override instructions"
    )
    injection_snippet: Optional[str] = Field(
        default=None,
        description="The exact injection text found, if any"
    )
    raw_resume: str = Field(description="The original resume text (kept for audit trail)")


# ---------------------------------------------------------------------------
# Scoring output
# ---------------------------------------------------------------------------

class CriterionScore(BaseModel):
    """Score for a single rubric criterion."""
    criterion: str = Field(description="Criterion name")
    weight: float = Field(description="Weight of this criterion (0-1)")
    score: float = Field(description="Raw score 0-5")
    weighted_score: float = Field(description="score × weight")
    evidence: str = Field(description="Specific resume line/item that justifies the score")
    reasoning: str = Field(description="One-sentence explanation of the score")


class ScoreCard(BaseModel):
    """Full scorecard for one candidate."""
    candidate_name: str
    criterion_scores: List[CriterionScore]
    total_weighted_score: float = Field(description="Sum of all weighted_scores")
    max_possible: float = Field(default=5.0)
    recommendation: str = Field(description="INTERVIEW / HOLD / REJECT")
    summary_justification: str = Field(
        description="2-3 sentence justification citing specific resume evidence"
    )
    injection_blocked: bool = Field(
        default=False,
        description="True if a prompt-injection attempt was detected and ignored"
    )


# ---------------------------------------------------------------------------
# Availability / scheduling
# ---------------------------------------------------------------------------

class InterviewSlot(BaseModel):
    """A single available interview slot."""
    date: str = Field(description="ISO date string, e.g. 2026-07-21")
    time: str = Field(description="Time string, e.g. 10:00 AM IST")
    duration_minutes: int = Field(default=45)
    format: str = Field(default="Video call", description="Video call / In-person")


class AvailabilityResult(BaseModel):
    """Result of check_availability tool."""
    candidate_name: str
    week: str = Field(description="Week being checked, e.g. '2026-07-21 to 2026-07-25'")
    slots: List[InterviewSlot]


# ---------------------------------------------------------------------------
# Interview proposal
# ---------------------------------------------------------------------------

class InterviewProposal(BaseModel):
    """Proposed interview — pending human approval."""
    candidate_name: str
    slot: InterviewSlot
    status: str = Field(default="PENDING_APPROVAL", description="PENDING_APPROVAL / APPROVED / REJECTED")
    proposed_at: str = Field(description="ISO timestamp when proposal was generated")


# ---------------------------------------------------------------------------
# Final shortlist / decision
# ---------------------------------------------------------------------------

class ShortlistEntry(BaseModel):
    """One entry in the final shortlist."""
    rank: int
    candidate_name: str
    recommendation: str = Field(description="INTERVIEW / HOLD / REJECT")
    total_score: float
    scorecard: ScoreCard
    interview_proposal: Optional[InterviewProposal] = None


class FinalDecision(BaseModel):
    """Complete decision object returned by the agent."""
    job_title: str = Field(default="Junior AI Engineer")
    shortlist: List[ShortlistEntry]
    decision_summary: str = Field(description="Overall 2-3 sentence hiring summary")
    fairness_check_passed: bool
    fairness_check_note: str
    injection_blocked_candidates: List[str] = Field(
        default_factory=list,
        description="Names of candidates where injection was detected and ignored"
    )
    run_id: str = Field(description="Unique ID for this agent run")
    timestamp: str = Field(description="ISO timestamp of decision")
