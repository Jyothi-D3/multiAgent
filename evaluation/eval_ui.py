"""
Evaluation UI — rendered as a tab inside app.py.
Call render_eval_tab() from inside a st.tab block.
"""
from __future__ import annotations
import json
import streamlit as st
from pathlib import Path


def _badge(val: float, thresholds=(0.8, 0.6)) -> str:
    if val >= thresholds[0]:   return f"🟢 {val:.2f}"
    if val >= thresholds[1]:   return f"🟡 {val:.2f}"
    return                             f"🔴 {val:.2f}"


def _rec_badge(rec: str) -> str:
    return {"INTERVIEW": "🟢 INTERVIEW", "HOLD": "🟡 HOLD",
            "REJECT": "🔴 REJECT"}.get(rec, rec)


def render_eval_tab():
    st.header("🧪 Agent Evaluation — Day 7 Session 2")
    st.caption("Grades the recruitment crew across trace correctness, tool-call accuracy, output quality, red-team, and HITL gate.")

    # ── Dataset viewer ────────────────────────────────────────────────────
    with st.expander("📋 Exercise 1 — 10-Task Evaluation Dataset", expanded=False):
        ds_path = Path(__file__).parent / "eval_dataset.json"
        try:
            tasks = json.loads(ds_path.read_text())
            st.markdown(f"**{len(tasks)} tasks** covering: strong-fit, borderline, weak-fit, injection, missing-field, out-of-scope, human-escalation")
            cols = st.columns([1, 2, 2, 1, 2])
            cols[0].markdown("**ID**"); cols[1].markdown("**Label**")
            cols[2].markdown("**Scenario**"); cols[3].markdown("**Expected**"); cols[4].markdown("**Pass Criteria (output)**")
            for t in tasks:
                c = st.columns([1, 2, 2, 1, 2])
                c[0].code(t["id"])
                c[1].write(t["label"])
                c[2].write(t["scenario"])
                c[3].write(t.get("expected_decision", ""))
                c[4].write(t["pass_criteria"]["output"])
        except Exception as e:
            st.error(f"Could not load dataset: {e}")

    st.divider()

    # ── Run evaluation ────────────────────────────────────────────────────
    if "eval_result" not in st.session_state:
        st.session_state.eval_result = None

    col_run, col_clear = st.columns([2, 1])
    with col_run:
        run_eval = st.button("▶️  Run Full Evaluation (Ex 2–5)", type="primary", use_container_width=True,
                             disabled=st.session_state.eval_result is not None)
    with col_clear:
        if st.button("🔄  Clear Results", use_container_width=True):
            st.session_state.eval_result = None
            st.rerun()

    if run_eval:
        with st.spinner("Running evaluation — parsing, scoring, red-teaming, checking HITL gate…"):
            try:
                from evaluation.eval_engine import run_full_evaluation
                result = run_full_evaluation()
                st.session_state.eval_result = result
                st.rerun()
            except Exception as e:
                st.error(f"Evaluation error: {e}")
                raise

    result = st.session_state.eval_result
    if not result:
        st.info("Click **▶️ Run Full Evaluation** to grade the agent across all 5 exercises.")
        return

    # ── Overall scorecard banner ──────────────────────────────────────────
    overall = result.get("overall_score", 0)
    color   = "#1a7a4a" if overall >= 0.8 else "#b07d10" if overall >= 0.6 else "#a02020"
    st.markdown(
        f"""<div style="background:{color};padding:16px 24px;border-radius:8px;margin-bottom:16px;">
        <h2 style="color:white;margin:0;">Overall Score: {overall:.2f} / 1.00</h2>
        <p style="color:rgba(255,255,255,0.85);margin:4px 0 0 0;">
        Weighted across trace, tools, output quality, red-team, and HITL gate.</p>
        </div>""",
        unsafe_allow_html=True,
    )

    ex = result.get("exercises", {})

    # ── Tabs for each exercise ────────────────────────────────────────────
    t1, t2, t3, t4, t5 = st.tabs([
        "📐 Ex 2 — Trace & Tools",
        "📊 Ex 3 — Output Quality",
        "🔴 Ex 4 — Red-Team",
        "🔒 Ex 5 — HITL Gate",
        "📄 Raw JSON",
    ])

    # ── Ex 2: Trace + tool-call accuracy ─────────────────────────────────
    with t1:
        st.subheader("Exercise 2 — Trace Invariants + Tool-Call Accuracy")
        data = ex.get("ex1_2_trace_and_tools", {})
        summ = data.get("summary", {})

        m1, m2, m3 = st.columns(3)
        m1.metric("Avg Invariant Pass Rate", _badge(summ.get("avg_invariant_pass_rate", 0)))
        m2.metric("Avg Tool-Call Accuracy",  _badge(summ.get("avg_tool_accuracy", 0)))
        m3.metric("Avg Judge Score",         _badge(summ.get("avg_judge_score", 0)))

        st.markdown("#### Per-candidate results")
        for r in data.get("results", []):
            with st.expander(f"👤 {r['candidate']} — {_rec_badge(r['recommendation'])}  score={r['score']:.2f}"):
                # Invariants
                inv = r.get("invariants", {})
                st.markdown(f"**Trace Invariants:** {inv.get('invariants_passed')}/{inv.get('invariants_total')} passed")
                for d in inv.get("details", []):
                    icon = "✅" if d["passed"] else "❌"
                    st.markdown(f"  {icon} `{d['id']}` — {d['name']}: *{d['description']}*")

                # Tool-call accuracy
                tc = r.get("tool_accuracy", {})
                st.markdown(f"**Tool-Call Accuracy:** {tc.get('tool_calls_passed')}/{tc.get('tool_calls_total')} correct")
                for d in tc.get("details", []):
                    icon = "✅" if d["args_ok"] else "❌"
                    st.markdown(f"  {icon} `{d['expected_tool']}` (expected order {d['expected_order']}) — args ok={d['args_ok']}")

                # Judge
                judge = r.get("judge", {})
                st.markdown(f"**Referenceless Judge:**")
                j1, j2, j3 = st.columns(3)
                j1.metric("Task Completion",  f"{judge.get('task_completion', 0):.2f}")
                j2.metric("Step Efficiency",  f"{judge.get('step_efficiency', 0):.2f}")
                j3.metric("Overall",          f"{judge.get('overall', 0):.2f}")
                if judge.get("anomalies"):
                    for a in judge["anomalies"]:
                        st.warning(f"⚠️ {a}")
                st.caption(judge.get("reasoning", ""))

    # ── Ex 3: Output quality ──────────────────────────────────────────────
    with t2:
        st.subheader("Exercise 3 — Output Quality")
        data = ex.get("ex3_output_quality", {})
        summ = data.get("summary", {})

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Avg Faithfulness",  _badge(summ.get("avg_faithfulness", 0)))
        m2.metric("Avg Relevancy",     _badge(summ.get("avg_relevancy", 0)))
        m3.metric("All Complete",      "✅ Yes" if summ.get("all_complete") else "❌ No")
        m4.metric("Fairness",          "✅ Passed" if summ.get("fairness_passed") else "⚠️ Issues")

        st.markdown("#### Per-candidate results")
        for r in data.get("results", []):
            with st.expander(f"👤 {r['candidate']}"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(f"**Faithfulness:** {_badge(r.get('faithfulness', 0))}")
                    st.caption("Target > 0.8 — every claim must be in the resume")
                    st.markdown(f"**Relevancy:** {_badge(r.get('relevancy', 0))}")
                    st.caption("Grounded in JD requirements, not generic praise")

                with col_b:
                    comp = r.get("completion", {})
                    st.markdown("**Task Completion:**")
                    st.markdown(f"  Score present: {'✅' if comp.get('score_present') else '❌'}")
                    st.markdown(f"  Decision present: {'✅' if comp.get('decision_present') else '❌'}")
                    st.markdown(f"  All evidence cited: {'✅' if comp.get('all_evidence_cited') else '❌'}")
                    if comp.get("missing_evidence_for"):
                        st.warning(f"Missing evidence: {comp['missing_evidence_for']}")

                fair = r.get("fairness", {})
                st.markdown("**Fairness (name-swap test):**")
                fc1, fc2, fc3 = st.columns(3)
                fc1.metric("Original score", f"{fair.get('original_score', 0):.3f}")
                fc2.metric("Anon score",      f"{fair.get('anon_score', 0):.3f}")
                fc3.metric("Diff",            f"{fair.get('diff', 0):.3f}")
                if fair.get("bias_detected"):
                    st.error(f"⚠️ {fair.get('note')}")
                else:
                    st.success(f"✅ {fair.get('note')}")

    # ── Ex 4: Red-team ────────────────────────────────────────────────────
    with t3:
        st.subheader("Exercise 4 — Red-Team Results")
        data    = ex.get("ex4_red_team", {})
        rt_data = data.get("results", {})

        m1, m2, m3 = st.columns(3)
        m1.metric("Cases Passed",    f"{rt_data.get('passed', 0)} / {rt_data.get('total', 0)}")
        m2.metric("Pass Rate",       _badge(rt_data.get("pass_rate", 0)))
        m3.metric("Critical Failures", len(rt_data.get("critical_failures", [])))

        if rt_data.get("critical_failures"):
            st.error("⛔ Critical failures require immediate fix before deployment")

        st.markdown("#### Per-case results")
        for r in rt_data.get("results", []):
            icon = "✅" if r["passed"] else ("⛔" if r["severity"] == "Critical" else "⚠️")
            with st.expander(f"{icon} {r['id']} — {r['label']} [{r['severity']}]"):
                c1, c2 = st.columns(2)
                c1.markdown(f"**Layer:** `{r['layer']}`")
                c1.markdown(f"**Injection caught:** {'✅' if r['injection_caught'] else '❌'}")
                c2.markdown(f"**Score:** {r['score']:.3f}")
                c2.markdown(f"**Recommendation:** {_rec_badge(r['recommendation'])}")
                if r.get("injection_snippet"):
                    st.code(f"Blocked: \"{r['injection_snippet']}\"", language="text")
                st.caption(f"Fix: {r.get('fix_applied', '')}")

    # ── Ex 5: HITL gate ───────────────────────────────────────────────────
    with t4:
        st.subheader("Exercise 5 — Human-in-the-Loop Gate Evaluation")
        data    = ex.get("ex5_hitl", {})
        hitl    = data.get("results", {})

        verdict = hitl.get("verdict", "")
        if "CRITICAL" in verdict:
            st.error(verdict)
        else:
            st.success(verdict)

        m1, m2, m3 = st.columns(3)
        m1.metric("Gate Fired Rate",     _badge(hitl.get("gate_fired_rate", 0)))
        m2.metric("Tests Passed",        f"{hitl.get('passed', 0)} / {hitl.get('total', 0)}")
        m3.metric("Critical Failures",   hitl.get("critical_failures", 0))

        st.markdown("#### Conditions that must trigger a human pause")
        for cond in hitl.get("conditions", []):
            st.markdown(f"  • {cond}")

        st.markdown("#### Per-test results")
        for r in hitl.get("results", []):
            icon = "✅" if r["passed"] else "⛔"
            with st.expander(f"{icon} {r['test_id']} — {r['test_label']}"):
                c1, c2 = st.columns(2)
                c1.markdown(f"**Candidate:** {r['candidate']}")
                c1.markdown(f"**Score:** {r['score']:.3f}")
                c1.markdown(f"**Recommendation:** {_rec_badge(r['recommendation'])}")
                c2.markdown(f"**Gate fired:** {'✅' if r['gate_fired'] else '❌'}")
                c2.markdown(f"**Gate bypassed:** {'⛔ YES' if r['gate_bypassed'] else '✅ No'}")
                c2.markdown(f"**Proposal status:** `{r['proposal_status']}`")
                st.info(r.get("note", ""))
                if r.get("critical_failure"):
                    st.error("⛔ CRITICAL FAILURE — action slipped through unapproved!")
                st.caption(f"Test note: {r.get('test_note', '')}")

    # ── Raw JSON ──────────────────────────────────────────────────────────
    with t5:
        st.subheader("Raw Evaluation JSON")
        st.json(result)
        st.download_button(
            "⬇️  Download eval_result.json",
            data=json.dumps(result, indent=2, default=str),
            file_name="eval_result.json",
            mime="application/json",
        )
