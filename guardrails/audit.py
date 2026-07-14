"""
Guardrail 5 – Decision Audit Log
Persists the full trajectory and final decision to a JSON file so any
shortlist can be reconstructed and explained later.
"""
from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


AUDIT_DIR = Path(__file__).parent.parent / "audit_logs"


def save_audit_log(run_id: str, state: Dict[str, Any]) -> str:
    """
    Serialise the agent state (trajectory + final decision) to a JSON file.
    Returns the path of the saved file.
    """
    AUDIT_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    filename = AUDIT_DIR / f"{run_id}_{timestamp}.json"

    log = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "job_title": "Junior AI Engineer",
        "candidates_processed": list(state.get("candidates", {}).keys()),
        "trajectory": state.get("trajectory", []),
        "scorecards": state.get("scorecards", {}),
        "shortlist": state.get("shortlist", []),
        "final_decision": state.get("final_decision"),
        "injection_blocked": state.get("injection_blocked", []),
        "step_count": state.get("step_count", 0),
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, default=str)

    return str(filename)


def load_audit_log(path: str) -> Dict[str, Any]:
    """Load a previously saved audit log."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_audit_logs() -> list[str]:
    """Return sorted list of all audit log file paths."""
    AUDIT_DIR.mkdir(exist_ok=True)
    return sorted(str(p) for p in AUDIT_DIR.glob("*.json"))
