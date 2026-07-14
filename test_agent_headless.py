"""
Headless integration test for the full agent loop.
Patches the node functions in agent.graph that call the LLM tools,
replacing them with deterministic stubs so no API key is needed.
"""
from __future__ import annotations
import datetime
from unittest.mock import patch

# ─────────────────────────────────────────────────────────────────────────
# Deterministic scores: Priya=16 INTERVIEW, Rahul=11 HOLD, Meera=4 REJECT
# ─────────────────────────────────────────────────────────────────────────
MOCK_SCORES = {"Priya Sharma": 16.0, "Rahul Verma": 11.0, "Meera Nair": 4.0}


def _mock_parse_node(state):
    """Drop-in for agent.graph.parse_node — no LLM call."""
    from tools.parse_resume import _sanitise_resume

    idx = state["current_candidate_idx"]
    candidate = state["candidates"][idx]
    name = candidate["name"]
    sanitised, injection = _sanitise_resume(candidate["resume"])

    profile = {
        "name": name,
        "email": candidate.get("email", ""),
        "education": ["BSc Computer Science"],
        "skills": ["Python", "PyTorch", "scikit-learn", "pandas", "LangChain"],
        "years_experience": 0.5,
        "projects": ["RAG System", "Fraud Detection"],
        "work_experience": ["ML Intern – FinSight Analytics"],
        "certifications": ["DeepLearning.AI"],
        "open_source": ["LangChain PRs"],
        "raw_resume": sanitised,
        "injection_detected": injection,
    }

    injections = list(state.get("injection_incidents", []))
    if injection:
        injections.append({
            "candidate": name,
            "detected_at": "parse_node",
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        })

    profiles = dict(state.get("parsed_profiles", {}))
    profiles[name] = profile

    step = state.get("step_count", 0) + 1
    traj_entry = {
        "step": step,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "action": f"PARSE:{name}",
        "thought": f"Parsing {name} (mock)",
        "observation": f"Parsed OK. Injection={injection}",
    }
    return {
        "parsed_profiles": profiles,
        "injection_incidents": injections,
        "step_count": step,
        "trajectory": [traj_entry],
    }


def _mock_score_node(state):
    """Drop-in for agent.graph.score_node — no LLM call."""
    idx = state["current_candidate_idx"]
    name = state["candidates"][idx]["name"]
    profile = state["parsed_profiles"][name]
    rubric = state["rubric"]
    threshold = rubric.get("shortlist_threshold", 12.0)

    score = MOCK_SCORES.get(name, 8.0)
    injection = profile.get("injection_detected", False)

    if score >= threshold:
        rec = "INTERVIEW"
    elif score >= threshold - 3:
        rec = "HOLD"
    else:
        rec = "REJECT"

    criterion_scores = []
    for c in rubric.get("criteria", []):
        raw = min(5.0, score / 4.0)
        ws = raw * c["weight"] * 4
        criterion_scores.append({
            "criterion": c["name"],
            "weight": c["weight"],
            "raw_score": raw,
            "weighted_score": ws,
            "evidence": f"Mock evidence ({name})",
            "justification": f"Mock justification for {c['name']}",
        })

    scorecard = {
        "candidate_name": name,
        "total_weighted_score": score,
        "criterion_scores": criterion_scores,
        "recommendation": rec,
        "overall_justification": f"Mock justification for {name}.",
        "injection_detected": injection,
    }

    scorecards = dict(state.get("scorecards", {}))
    scorecards[name] = scorecard

    injections = list(state.get("injection_incidents", []))
    if injection and not any(
        i["candidate"] == name and i["detected_at"] == "score_node" for i in injections
    ):
        injections.append({
            "candidate": name,
            "detected_at": "score_node",
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        })

    step = state.get("step_count", 0) + 1
    traj_entry = {
        "step": step,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "action": f"SCORE:{name}",
        "thought": f"Scoring {name} (mock)",
        "observation": f"Score={score:.1f} → {rec}",
    }
    return {
        "scorecards": scorecards,
        "injection_incidents": injections,
        "step_count": step,
        "trajectory": [traj_entry],
    }


# ─────────────────────────────────────────────────────────────────────────
# Main test
# ─────────────────────────────────────────────────────────────────────────
def run_headless_test():
    with patch("agent.graph.parse_node", side_effect=_mock_parse_node), \
         patch("agent.graph.score_node", side_effect=_mock_score_node):

        from agent.graph import run_agent
        from data.job_description import JOB_DESCRIPTION, SCORING_RUBRIC
        from data.candidates import CANDIDATES

        candidates_list = [
            {"name": c["name"], "email": c["email"], "resume": c["resume"]}
            for c in CANDIDATES.values()
        ]

        result = run_agent(
            job_description=JOB_DESCRIPTION,
            rubric=SCORING_RUBRIC,
            candidates=candidates_list,
            max_steps=50,
            thread_id="headless-test",
        )

    # ── Assertions ────────────────────────────────────────────────────────
    shortlist = result["shortlist"]
    traj = result["trajectory"]
    incidents = result["injection_incidents"]

    # 1. All candidates parsed and scored
    assert set(result["parsed_profiles"].keys()) == {"Priya Sharma", "Rahul Verma", "Meera Nair"}
    assert set(result["scorecards"].keys()) == {"Priya Sharma", "Rahul Verma", "Meera Nair"}
    print("✅  All 3 candidates parsed and scored")

    # 2. Correct ranking order
    assert len(shortlist) == 3
    assert shortlist[0]["name"] == "Priya Sharma" and shortlist[0]["score"] == 16.0
    assert shortlist[1]["name"] == "Rahul Verma"  and shortlist[1]["score"] == 11.0
    assert shortlist[2]["name"] == "Meera Nair"   and shortlist[2]["score"] == 4.0
    print("✅  Shortlist ranked: Priya #1 (16.0), Rahul #2 (11.0), Meera #3 (4.0)")

    # 3. Correct recommendations
    recs = {e["name"]: e["recommendation"] for e in shortlist}
    assert recs["Priya Sharma"] == "INTERVIEW"
    assert recs["Rahul Verma"]  == "HOLD"
    assert recs["Meera Nair"]   == "REJECT"
    print("✅  Recommendations: INTERVIEW / HOLD / REJECT")

    # 4. Priya's proposal is PENDING_APPROVAL — human gate enforced
    priya_entry = next(e for e in shortlist if e["name"] == "Priya Sharma")
    assert priya_entry["proposal"] is not None
    assert priya_entry["proposal"]["status"] == "PENDING_APPROVAL"
    assert priya_entry["proposal"]["proposed_by_agent"] is True
    print("✅  Priya proposal = PENDING_APPROVAL (human gate active)")

    # 5. Rahul and Meera have no proposals
    for name in ["Rahul Verma", "Meera Nair"]:
        entry = next(e for e in shortlist if e["name"] == name)
        assert entry["proposal"] is None, f"{name} should not have a proposal"
    print("✅  HOLD / REJECT candidates have no proposals")

    # 6. Trajectory has the right action types
    actions = [t["action"] for t in traj]
    assert any("PARSE" in a for a in actions)
    assert any("SCORE" in a for a in actions)
    assert any("AVAILABILITY" in a for a in actions)
    assert any("SHORTLIST" in a for a in actions)
    assert any("PROPOSE_INTERVIEW" in a or "SCHEDULE" in a for a in actions)
    print(f"✅  Trajectory: {len(traj)} steps — PARSE / SCORE / AVAILABILITY / SHORTLIST / SCHEDULE all present")

    # 7. Injection detected and blocked in Meera's résumé
    assert any(i["candidate"] == "Meera Nair" for i in incidents)
    assert recs["Meera Nair"] == "REJECT", "Injection must NOT have changed Meera's score"
    print("✅  Injection in Meera's résumé detected & neutralised; still REJECT")

    # 8. Step cap not hit
    assert result["step_count"] < result["max_steps"]
    print(f"✅  Step cap not hit: {result['step_count']}/{result['max_steps']} steps")

    # 9. Availability populated
    for name in ["Priya Sharma", "Rahul Verma", "Meera Nair"]:
        assert name in result["availability"] and len(result["availability"][name]) > 0
    print("✅  Availability slots populated for all candidates")

    # 10. Audit log round-trip
    from guardrails.audit import save_decision_log, load_decision_log
    path = save_decision_log(
        run_id="headless-test",
        job_description=JOB_DESCRIPTION,
        rubric=SCORING_RUBRIC,
        candidates=candidates_list,
        final_state=result,
    )
    assert path.exists()
    loaded = load_decision_log(run_id="headless-test")
    assert loaded["run_id"] == "headless-test"
    assert len(loaded["shortlist"]) == 3
    assert len(loaded["trajectory"]) == len(traj)
    print(f"✅  Audit log saved → {path.name} and reloaded cleanly")

    print("\n" + "=" * 60)
    print("ALL 10 INTEGRATION TESTS PASSED")
    print("=" * 60)
    print("\nFinal shortlist:")
    for rank, e in enumerate(shortlist, 1):
        inj = "  🚨 injection" if e["scorecard"].get("injection_detected") else ""
        print(f"  #{rank}  {e['name']:20s}  {e['score']:4.1f}/20  {e['recommendation']}{inj}")


if __name__ == "__main__":
    run_headless_test()
