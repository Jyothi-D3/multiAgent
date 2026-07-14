"""
Tool 3 – check_availability  (READ-ONLY mock tool)
Returns mock interview slots for a candidate in a given week.
Safe to call freely – no side effects.
"""
from __future__ import annotations
from langchain_core.tools import tool
from tools.models import AvailabilityResult, InterviewSlot


# Mock calendar data – keyed by candidate name (lower-case)
_MOCK_SLOTS: dict[str, list[dict]] = {
    "priya sharma": [
        {"date": "2026-07-21", "time": "10:00 AM IST", "duration_minutes": 45, "format": "Video call"},
        {"date": "2026-07-22", "time": "02:00 PM IST", "duration_minutes": 45, "format": "Video call"},
        {"date": "2026-07-24", "time": "11:00 AM IST", "duration_minutes": 45, "format": "Video call"},
    ],
    "rahul verma": [
        {"date": "2026-07-21", "time": "03:00 PM IST", "duration_minutes": 45, "format": "Video call"},
        {"date": "2026-07-23", "time": "10:00 AM IST", "duration_minutes": 45, "format": "Video call"},
    ],
    "meera nair": [
        {"date": "2026-07-22", "time": "11:00 AM IST", "duration_minutes": 45, "format": "Video call"},
    ],
}

_DEFAULT_SLOTS = [
    {"date": "2026-07-21", "time": "10:00 AM IST", "duration_minutes": 45, "format": "Video call"},
]


@tool
def check_availability(candidate_name: str, week: str) -> dict:
    """
    Check interview availability for a candidate during a specified week.
    This is a read-only tool – safe to call without human approval.

    Args:
        candidate_name: Full name of the candidate.
        week: Week string, e.g. '2026-07-21 to 2026-07-25'.

    Returns:
        A dict matching the AvailabilityResult schema with available slots.
    """
    key = candidate_name.lower().strip()
    raw_slots = _MOCK_SLOTS.get(key, _DEFAULT_SLOTS)

    slots = [InterviewSlot(**s) for s in raw_slots]

    result = AvailabilityResult(
        candidate_name=candidate_name,
        week=week,
        slots=slots,
    )
    return result.model_dump()
