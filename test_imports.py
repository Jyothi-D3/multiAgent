"""Full import check — no API key needed."""
# Data layer
from data.job_description import JOB_DESCRIPTION, SCORING_RUBRIC
from data.candidates import CANDIDATES

# Tools
from tools.models import CandidateProfile, ScoreCard, AvailabilitySlot, InterviewProposal
from tools.check_availability import check_availability
from tools.propose_interview import propose_interview
from tools.parse_resume import parse_resume, _sanitise_resume
from tools.score_candidate import score_candidate

# Agent
from agent.state import AgentState
from agent.graph import build_graph, run_agent

# Guardrails
from guardrails.fairness import fairness_check
from guardrails.audit import save_decision_log, load_decision_log, AUDIT_DIR

print("JD length:", len(JOB_DESCRIPTION))
print("Rubric criteria:", [c["name"] for c in SCORING_RUBRIC["criteria"]])
print("Candidates:", list(CANDIDATES.keys()))
print("Audit dir:", AUDIT_DIR)

# Compile graph
g = build_graph()
print("Graph nodes:", [n for n in g.nodes if not n.startswith("_")])

print("\nAll imports OK.")
