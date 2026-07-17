"""
TechVest Recruitment Agent – Streamlit UI
Two tabs:
  Tab 1 – Shortlist: ranked candidates with verdict, scores, justification, approval gate
  Tab 2 – Trajectory: full step-by-step reasoning trace + guardrail status + audit log
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TechVest Recruitment Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Lazy imports (only after page config) ────────────────────────────────────
from data import JOB_DESCRIPTION, SCORING_RUBRIC, CANDIDATES
from agent.graph import run_agent
from guardrails.audit import list_audit_logs, load_audit_log

# ── Session state defaults ────────────────────────────────────────────────────
for key, default in {
    "agent_result": None,
    "run_complete": False,
    "approvals": {},          # candidate_name -> True/False
    "run_id": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ── Helpers ───────────────────────────────────────────────────────────────────
VERDICT_COLORS = {
    "INTERVIEW": "#1a7a4a",
    "HOLD": "#b07d10",
    "REJECT": "#a02020",
}
VERDICT_BADGES = {
    "INTERVIEW": "🟢 INTERVIEW",
    "HOLD": "🟡 HOLD",
    "REJECT": "🔴 NOT A FIT",
}

def score_bar(score: float, max_score: float = 5.0) -> str:
    pct = min(int((score / max_score) * 100), 100)
    color = "#1a7a4a" if pct >= 60 else "#b07d10" if pct >= 40 else "#a02020"
    return (
        f'<div style="background:#e0e0e0;border-radius:6px;height:10px;width:100%;">'
        f'<div style="background:{color};width:{pct}%;height:10px;border-radius:6px;"></div>'
        f'</div><small>{score:.2f} / {max_score:.1f}</small>'
    )


# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🤖 TechVest Recruitment Agent")
    st.caption("Autonomous hiring agent powered by LangGraph")

    st.divider()
    st.subheader("📋 Role")
    st.info("**Junior AI Engineer** — TechVest, Bangalore")

    st.divider()
    st.subheader("📊 Scoring Rubric")
    for c in SCORING_RUBRIC["criteria"]:
        pct = int(c["weight"] * 100)
        st.markdown(f"**{c['name']}** — {pct}%")
        st.progress(pct / 100)

    st.divider()
    st.subheader("🛡️ Guardrails")

    result = st.session_state.agent_result

    g1 = "✅" if result and result.get("awaiting_human_approval") is not None else "⏳"
    g2 = "✅" if result else "⏳"
    g3_candidates = result.get("injection_blocked", []) if result else []
    g3 = f"✅ Blocked: {g3_candidates}" if g3_candidates else ("✅ None detected" if result else "⏳")
    fairness = result.get("fairness_result", {}) if result else {}
    g4 = ("✅ Passed" if fairness.get("passed") else "⚠️ Issues found") if result else "⏳"
    g5 = "✅ Saved" if result and result.get("final_decision") else "⏳"

    st.markdown(f"**G1 – Human gate:** {g1}")
    st.markdown(f"**G2 – Step cap (max 40):** {g2}")
    st.markdown(f"**G3 – Injection defence:** {g3}")
    st.markdown(f"**G4 – Fairness check:** {g4}")
    st.markdown(f"**G5 – Audit log:** {g5}")

    if result:
        st.caption(f"Steps used: {result.get('step_count', 0)} / {result.get('max_steps', 40)}")

    st.divider()

    # API key check — supports mistral / openai / openrouter
    provider = os.getenv("LLM_PROVIDER", "mistral").lower()
    if provider == "mistral":
        api_key = os.getenv("MISTRAL_API_KEY", "")
        key_ok = bool(api_key) and api_key != "your_mistral_api_key_here"
        model_name = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        key_ok = bool(api_key) and api_key != "your_openai_api_key_here"
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    else:
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        key_ok = bool(api_key) and api_key != "your_openrouter_api_key_here"
        model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

    if not key_ok:
        st.error(f"⚠️ API key not set for provider: {provider}")
    else:
        st.success(f"✅ {provider.capitalize()} key loaded")

    st.caption(f"Model: {model_name}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ═════════════════════════════════════════════════════════════════════════════
st.title("TechVest Recruitment Agent")
st.caption("Autonomous resume parsing → scoring → shortlisting → interview scheduling")

tab_shortlist, tab_trajectory, tab_eval = st.tabs([
    "📋 Shortlist",
    "🔍 Trajectory & Guardrails",
    "🧪 Evaluation",
])


# ─────────────────────────────────────────────────────────────────────────────
# RUN BUTTON (shown above tabs)
# ─────────────────────────────────────────────────────────────────────────────
col_run, col_reset = st.columns([2, 1])
with col_run:
    run_btn = st.button("▶️  Run Agent", type="primary", use_container_width=True,
                        disabled=st.session_state.run_complete)
with col_reset:
    if st.button("🔄  Reset", use_container_width=True):
        st.session_state.agent_result = None
        st.session_state.run_complete = False
        st.session_state.approvals = {}
        st.session_state.run_id = None
        st.rerun()

if run_btn:
    provider = os.getenv("LLM_PROVIDER", "mistral").lower()
    if provider == "mistral":
        api_key = os.getenv("MISTRAL_API_KEY", "")
        key_ok = bool(api_key) and api_key != "your_mistral_api_key_here"
    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        key_ok = bool(api_key) and api_key != "your_openai_api_key_here"
    else:
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        key_ok = bool(api_key) and api_key != "your_openrouter_api_key_here"

    if not key_ok:
        st.error(f"Please set the API key for provider '{provider}' in your .env file before running.")
    else:
        with st.spinner("Agent running… parsing, scoring, and ranking candidates…"):
            try:
                result = run_agent(
                    job_description=JOB_DESCRIPTION,
                    rubric=SCORING_RUBRIC,
                    candidates={name: info["resume"] for name, info in CANDIDATES.items()},
                    max_steps=40,
                )
                st.session_state.agent_result = result
                st.session_state.run_complete = True
                st.session_state.run_id = result.get("run_id")
                st.rerun()
            except Exception as e:
                st.error(f"Agent error: {e}")
                raise


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 – SHORTLIST
# ═════════════════════════════════════════════════════════════════════════════
with tab_shortlist:
    result = st.session_state.agent_result

    if not result:
        st.info("Click **▶️ Run Agent** to start. The agent will parse all three resumes, score them against the rubric, and produce a ranked shortlist.")
        st.divider()
        st.subheader("Candidates")
        for name, info in CANDIDATES.items():
            with st.expander(f"📄 {info['name']}"):
                st.text(info["resume"])
    else:
        shortlist = result.get("shortlist", [])

        if result.get("error"):
            st.error(f"Agent error: {result['error']}")

        st.subheader(f"Ranked Shortlist  —  Run `{result.get('run_id')}`")
        st.caption(result.get("final_decision", {}).get("decision_summary", ""))

        for entry in shortlist:
            name = entry["candidate_name"]
            rec = entry.get("recommendation", "REJECT")
            score = entry.get("total_score", 0.0)
            sc = entry.get("scorecard", {})
            color = VERDICT_COLORS.get(rec, "#555")
            badge = VERDICT_BADGES.get(rec, rec)

            with st.container():
                st.markdown(
                    f"""<div style="border-left:5px solid {color};padding:12px 16px;
                    margin-bottom:8px;background:#fafafa;border-radius:4px;">
                    <h3 style="margin:0;color:{color};">#{entry['rank']} &nbsp; {name} &nbsp;
                    <span style="font-size:0.85em;">{badge}</span></h3>
                    </div>""",
                    unsafe_allow_html=True,
                )

                c1, c2 = st.columns([3, 2])

                with c1:
                    st.markdown("**Overall Score**")
                    st.markdown(score_bar(score), unsafe_allow_html=True)
                    st.markdown(f"**Justification:** {sc.get('summary_justification', 'N/A')}")

                    if sc.get("injection_blocked"):
                        st.warning("⚠️ Prompt injection detected in this resume — ignored. Scored on actual qualifications only.")

                with c2:
                    with st.expander("📊 Per-criterion scores"):
                        for cs in sc.get("criterion_scores", []):
                            st.markdown(
                                f"**{cs['criterion']}** (×{cs['weight']}) → "
                                f"**{cs['score']}/5** (weighted: {cs['weighted_score']:.2f})"
                            )
                            st.caption(f"Evidence: {cs['evidence']}")
                            st.caption(f"Reasoning: {cs['reasoning']}")
                            st.divider()

                # ── HITL Approval gate for INTERVIEW candidates ────────────────
                if rec == "INTERVIEW":
                    proposal = entry.get("interview_proposal")
                    if proposal:
                        slot = proposal.get("slot", {})
                        st.markdown("---")
                        st.markdown("### 🗓️ Interview Scheduling — Pending Approval")
                        st.markdown(
                            f"**Proposed slot:** {slot.get('date')} at {slot.get('time')} "
                            f"({slot.get('duration_minutes')} min, {slot.get('format')})"
                        )
                        st.warning(
                            "⛔ **Human approval required** — `propose_interview` will not fire "
                            "until you click Approve below."
                        )

                        approved = st.session_state.approvals.get(name)
                        if approved is None:
                            col_a, col_r = st.columns(2)
                            with col_a:
                                if st.button(f"✅ Approve interview — {name}", key=f"approve_{name}"):
                                    st.session_state.approvals[name] = True
                                    st.rerun()
                            with col_r:
                                if st.button(f"❌ Reject proposal — {name}", key=f"reject_{name}"):
                                    st.session_state.approvals[name] = False
                                    st.rerun()
                        elif approved:
                            st.success(f"✅ Interview approved for {name} on {slot.get('date')} at {slot.get('time')}")
                        else:
                            st.error(f"❌ Interview proposal rejected for {name}")

                st.markdown("---")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 – TRAJECTORY & GUARDRAILS
# ═════════════════════════════════════════════════════════════════════════════
with tab_trajectory:
    result = st.session_state.agent_result

    if not result:
        st.info("Run the agent first to see the reasoning trajectory.")
    else:
        traj = result.get("trajectory", [])

        # ── Full reasoning trace ──────────────────────────────────────────
        st.subheader("🧠 Reasoning Trace")
        st.caption(f"Total steps: {len(traj)}")

        for step in traj:
            tool = step.get("tool", "none")
            icon = {
                "parse_resume": "📄",
                "score_candidate": "📊",
                "check_availability": "📅",
                "propose_interview": "🗓️",
                "fairness_check": "⚖️",
                "save_audit_log": "💾",
            }.get(tool, "🔹")

            label = f"{icon} Step {step['step']} — {step.get('action', '')} ({tool})"
            with st.expander(label):
                st.markdown(f"**💭 Thought:** {step.get('thought', '')}")
                st.markdown(f"**⚡ Action:** `{step.get('action', '')}` via `{tool}`")
                if step.get("args"):
                    st.markdown(f"**📥 Args:** `{json.dumps(step.get('args', {}))}`")
                obs = step.get("observation", {})
                if isinstance(obs, dict):
                    st.markdown("**👁️ Observation:**")
                    st.json(obs)
                else:
                    st.markdown(f"**👁️ Observation:** {obs}")
                st.caption(f"🕐 {step.get('timestamp', '')}")

        st.divider()

        # ── Guardrail status panel ────────────────────────────────────────
        st.subheader("🛡️ Guardrail Status")

        g_col1, g_col2 = st.columns(2)

        with g_col1:
            st.markdown("**G1 – Human-in-the-loop gate**")
            proposals = result.get("proposals", {})
            if proposals:
                for cand, prop in proposals.items():
                    status = st.session_state.approvals.get(cand)
                    label = "APPROVED" if status else ("REJECTED" if status is False else "PENDING")
                    st.success(f"✅ Gate active for {cand} — {label}")
            else:
                st.info("No INTERVIEW candidates — gate not triggered")

            st.markdown("**G2 – Step cap**")
            steps = result.get("step_count", 0)
            cap = result.get("max_steps", 40)
            st.info(f"Used {steps} of {cap} steps — {'✅ within limit' if steps < cap else '⚠️ cap reached'}")

        with g_col2:
            st.markdown("**G3 – Prompt-injection defence**")
            blocked = result.get("injection_blocked", [])
            if blocked:
                st.error(f"⛔ Injection detected and blocked in: {', '.join(blocked)}")
                for cand in blocked:
                    prof = result.get("profiles", {}).get(cand, {})
                    snippet = prof.get("injection_snippet", "")
                    if snippet:
                        st.code(f'Blocked text: "{snippet}"', language="text")
            else:
                st.success("✅ No injection attempts detected")

            st.markdown("**G4 – Fairness check**")
            fairness = result.get("fairness_result", {})
            if fairness:
                if fairness.get("passed"):
                    st.success(f"✅ {fairness.get('note')}")
                else:
                    st.warning(f"⚠️ {fairness.get('note')}")
                for detail in fairness.get("details", []):
                    st.caption(f"• {detail}")
            else:
                st.info("Fairness check not yet run")

        st.divider()

        # ── Decision Audit Log ────────────────────────────────────────────
        st.subheader("💾 Decision Audit Log — G5")

        audit_logs = list_audit_logs()
        if audit_logs:
            latest = audit_logs[-1]
            st.success(f"✅ Audit log saved: `{Path(latest).name}`")
            with st.expander("📂 View full audit log"):
                try:
                    log_data = load_audit_log(latest)
                    st.json(log_data)
                except Exception as e:
                    st.error(f"Could not load audit log: {e}")

            if len(audit_logs) > 1:
                st.caption(f"Total audit logs on disk: {len(audit_logs)}")
        else:
            st.info("No audit logs saved yet")

        st.divider()

        # ── Final decision JSON ───────────────────────────────────────────
        st.subheader("📋 Final Decision Object")
        fd = result.get("final_decision", {})
        if fd:
            st.json({
                "run_id": fd.get("run_id"),
                "timestamp": fd.get("timestamp"),
                "decision_summary": fd.get("decision_summary"),
                "fairness_check_passed": fd.get("fairness_check_passed"),
                "injection_blocked_candidates": fd.get("injection_blocked_candidates"),
                "shortlist_summary": [
                    {
                        "rank": e.get("rank"),
                        "name": e.get("candidate_name"),
                        "recommendation": e.get("recommendation"),
                        "score": round(e.get("total_score", 0), 3),
                    }
                    for e in fd.get("shortlist", [])
                ],
            })

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 – EVALUATION (Day 7 Session 2)
# ═════════════════════════════════════════════════════════════════════════════
with tab_eval:
    from evaluation.eval_ui import render_eval_tab
    render_eval_tab()
