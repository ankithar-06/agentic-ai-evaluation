import os
import altair as alt
import pandas as pd
import streamlit as st

from agent import AGENT_PROFILES, get_api_config, run_profile_agent
from evaluator import load_questions
from report import generate_report

st.set_page_config(
    page_title="Agentic AI Evaluation Platform",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .agent-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 1rem;
        background-color: rgba(128, 128, 128, 0.04);
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_csv(path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return pd.read_csv(path)
    return None


def _safe_load_questions():
    if os.path.exists("questions.json"):
        try:
            return load_questions()
        except Exception:
            return []
    return []


st.title("Agentic AI Evaluation Platform")
st.caption(
    "Automated LLM Benchmarking · Response Time · Actual Token Usage · "
    "Concept Accuracy · Multi-Agent Ranking & Reporting"
)

perf_df = _load_csv("performance_results.csv")
comp_df = _load_csv("agent_comparison.csv")
summary_df = _load_csv("agent_comparison_summary.csv")
history_df = _load_csv("evaluation_history.csv")
questions = _safe_load_questions()
api_key, configured_model = get_api_config()

# --- Sidebar ---
with st.sidebar:
    st.header("Platform Configuration")
    st.write(f"**API Status:** {'Configured (OpenRouter)' if api_key else 'Not Configured (Read-Only View)'}")
    st.write(f"**Default Model:** `{configured_model}`")
    st.write(f"**Benchmark Questions:** `{len(questions)}`")
    st.write(f"**Agent Profiles:** `{len(AGENT_PROFILES)}`")

    with st.expander("Agent Profiles", expanded=False):
        for name, cfg in AGENT_PROFILES.items():
            st.markdown(f"**{name}** (`temp={cfg['temperature']}`)")
            st.caption(cfg["description"])

    with st.expander("Evaluation & Ranking Formula", expanded=False):
        st.markdown(
            """
            - **Concept Accuracy:** Fraction of expected key domain concepts present (`Pass >= 60%`).
            - **Precision / Recall / F1:** Word-level multiset overlap against reference answer.
            - **Quality Score (0–100):** `60% Accuracy + 25% Recall + 15% Conciseness`.
            - **Composite Rank (0–100):** `45% Accuracy + 20% Quality + 15% Speed + 10% Token Efficiency + 10% Reliability`.
            """
        )

    st.divider()
    st.subheader("Live Agent Playground")
    custom_q = st.text_area(
        "Test a live question across agents:",
        value="What is Retrieval-Augmented Generation (RAG)?",
        height=80,
    )
    selected_live_agents = st.multiselect(
        "Select agents to run:",
        options=list(AGENT_PROFILES.keys()),
        default=["Concise Agent", "Structured Analyst"],
    )
    run_live_btn = st.button("Run Live Comparison", type="primary", width="stretch")

if run_live_btn:
    if not api_key:
        st.error("OPENROUTER_API_KEY is not configured. Add it to .env or Streamlit Secrets to run live queries.")
    elif not custom_q.strip():
        st.warning("Please enter a question to evaluate.")
    elif not selected_live_agents:
        st.warning("Select at least one agent profile.")
    else:
        st.subheader("Live Multi-Agent Evaluation Result")
        cols = st.columns(len(selected_live_agents))
        for idx, agent_name in enumerate(selected_live_agents):
            with cols[idx]:
                with st.spinner(f"Running {agent_name}..."):
                    res = run_profile_agent(agent_name, custom_q.strip(), raise_on_error=False)
                st.markdown(f"#### {agent_name}")
                if res["status"] == "success":
                    st.caption(f"Model: `{res['model_used']}`")
                    m1, m2 = st.columns(2)
                    m1.metric("Latency", f"{res['response_time_seconds']:.2f} s")
                    m2.metric("Actual Tokens", res["total_tokens"])
                    st.markdown(res["answer"])
                else:
                    st.error(f"Failed: {res['error']}")
        st.divider()

if perf_df is None and comp_df is None:
    st.warning("No evaluation CSV files found yet. Run `python main.py` to generate benchmark results.")
    st.stop()

# --- Main Tabs ---
tab_overview, tab_compare, tab_accuracy, tab_responses, tab_tokens, tab_reports = st.tabs(
    [
        "Overview & Ranking",
        "Multi-Agent Comparison",
        "Accuracy & Metrics",
        "Side-by-Side Responses",
        "Token & Latency Analysis",
        "History & Reports",
    ]
)

# ---------------- TAB 1: OVERVIEW ----------------
with tab_overview:
    if summary_df is not None and not summary_df.empty:
        top_row = summary_df.sort_values("rank").iloc[0]
        avg_acc_all = summary_df["average_accuracy"].mean()
        avg_lat_all = summary_df["average_response_time"].mean()
        total_tok_all = int(summary_df["actual_tokens"].sum())
        avg_rel_all = summary_df["success_rate"].mean()

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Top Ranked Agent", str(top_row["agent"]), f"Score {top_row['overall_score']:.1f}/100")
        c2.metric("Mean Concept Accuracy", f"{avg_acc_all:.1%}")
        c3.metric("Mean Response Time", f"{avg_lat_all:.2f} s")
        c4.metric("Total Actual Tokens", f"{total_tok_all:,}")
        c5.metric("Mean Reliability", f"{avg_rel_all:.1%}")

        st.subheader("Agent Performance Leaderboard")
        display_lb = summary_df.sort_values("rank").copy()
        display_lb["average_accuracy"] = (display_lb["average_accuracy"] * 100).round(2)
        display_lb["pass_rate"] = (display_lb["pass_rate"] * 100).round(1)
        display_lb["success_rate"] = (display_lb["success_rate"] * 100).round(1)
        display_lb["average_response_time"] = display_lb["average_response_time"].round(3)
        display_lb["average_f1"] = display_lb["average_f1"].round(4)

        lb_cols = [
            c for c in [
                "rank", "agent", "overall_score", "average_accuracy", "pass_rate",
                "average_quality_score", "average_f1", "average_response_time",
                "actual_tokens", "success_rate", "total_cost_usd",
            ]
            if c in display_lb.columns
        ]
        st.dataframe(
            display_lb[lb_cols].rename(
                columns={
                    "rank": "Rank",
                    "agent": "Agent",
                    "overall_score": "Overall Score",
                    "average_accuracy": "Accuracy (%)",
                    "pass_rate": "Pass Rate (%)",
                    "average_quality_score": "Quality (/100)",
                    "average_f1": "Avg F1",
                    "average_response_time": "Avg Latency (s)",
                    "actual_tokens": "Actual Tokens",
                    "success_rate": "Reliability (%)",
                    "total_cost_usd": "Cost (USD)",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        # Overview chart
        chart_source = summary_df[["agent", "average_accuracy", "average_f1"]].melt(
            id_vars="agent", var_name="Metric", value_name="Score"
        )
        chart_source["Percentage"] = chart_source["Score"] * 100
        chart_source["Metric"] = chart_source["Metric"].replace(
            {"average_accuracy": "Concept Accuracy (%)", "average_f1": "Word-Level F1 (%)"}
        )
        overview_chart = (
            alt.Chart(chart_source)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("agent:N", title="Agent"),
                y=alt.Y("Percentage:Q", title="Score (%)", scale=alt.Scale(domain=[0, 105])),
                color=alt.Color("Metric:N", scale=alt.Scale(range=["#059669", "#7c3aed"])),
                xOffset="Metric:N",
                tooltip=["agent:N", "Metric:N", alt.Tooltip("Percentage:Q", format=".1f")],
            )
            .properties(height=340, title="Concept Accuracy vs Word-Level F1 by Agent")
        )
        st.altair_chart(overview_chart, width="stretch")

    elif perf_df is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Questions Evaluated", len(perf_df))
        c2.metric("Average Response Time", f"{perf_df['response_time_seconds'].mean():.2f} s")
        if "accuracy_score" in perf_df.columns:
            c3.metric("Concept Accuracy", f"{perf_df['accuracy_score'].mean():.1%}")
        else:
            c3.metric("Average F1", f"{perf_df['f1_score'].mean():.2%}")
        tok_col = "total_tokens_actual" if "total_tokens_actual" in perf_df.columns else "total_tokens_estimated"
        c4.metric("Total Tokens", f"{int(perf_df[tok_col].sum()):,}")
        st.info("Run `python compare_agents.py` and `python comparison_agent.py` to populate multi-agent comparisons.")

# ---------------- TAB 2: MULTI-AGENT COMPARISON ----------------
with tab_compare:
    if summary_df is None or comp_df is None:
        st.info("Multi-agent comparison data not generated yet. Run `python compare_agents.py` and `python comparison_agent.py`.")
    else:
        col_a, col_b = st.columns(2)
        with col_a:
            lat_chart = (
                alt.Chart(summary_df)
                .mark_bar(color="#0284c7", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("agent:N", title="Agent"),
                    y=alt.Y("average_response_time:Q", title="Average Latency (seconds)"),
                    tooltip=["agent:N", alt.Tooltip("average_response_time:Q", format=".3f")],
                )
                .properties(height=320, title="Average Response Time by Agent")
            )
            st.altair_chart(lat_chart, width="stretch")

        with col_b:
            tok_chart = (
                alt.Chart(summary_df)
                .mark_bar(color="#d97706", cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("agent:N", title="Agent"),
                    y=alt.Y("actual_tokens:Q", title="Total Actual Tokens"),
                    tooltip=["agent:N", "actual_tokens:Q", alt.Tooltip("avg_tokens_per_question:Q", format=".1f")],
                )
                .properties(height=320, title="Total Actual Token Consumption by Agent")
            )
            st.altair_chart(tok_chart, width="stretch")

        st.subheader("Accuracy vs. Latency vs. Token Tradeoff")
        tradeoff_df = summary_df.copy()
        tradeoff_df["accuracy_pct"] = tradeoff_df["average_accuracy"] * 100
        scatter = (
            alt.Chart(tradeoff_df)
            .mark_circle(opacity=0.85, stroke="#1e293b", strokeWidth=1.5)
            .encode(
                x=alt.X("average_response_time:Q", title="Average Response Time (s)"),
                y=alt.Y("accuracy_pct:Q", title="Concept Accuracy (%)", scale=alt.Scale(domain=[0, 105])),
                size=alt.Size("avg_tokens_per_question:Q", title="Avg Tokens/Question", scale=alt.Scale(range=[200, 1200])),
                color=alt.Color("agent:N", title="Agent"),
                tooltip=[
                    "agent:N",
                    alt.Tooltip("accuracy_pct:Q", title="Accuracy %", format=".1f"),
                    alt.Tooltip("average_response_time:Q", title="Latency (s)", format=".3f"),
                    alt.Tooltip("avg_tokens_per_question:Q", title="Avg Tokens", format=".1f"),
                    alt.Tooltip("overall_score:Q", title="Overall Score", format=".2f"),
                ],
            )
            .properties(height=350)
        )
        st.altair_chart(scatter, width="stretch")

# ---------------- TAB 3: ACCURACY & METRICS ----------------
with tab_accuracy:
    st.subheader("Question-Level Accuracy & Quality Breakdown")
    source_df = comp_df if comp_df is not None else perf_df
    if source_df is not None:
        if "agent" in source_df.columns:
            agents_avail = ["All"] + sorted(source_df["agent"].unique().tolist())
            chosen_agent = st.selectbox("Filter by Agent:", agents_avail)
            filtered = source_df if chosen_agent == "All" else source_df[source_df["agent"] == chosen_agent]
        else:
            filtered = source_df

        if "category" in filtered.columns:
            cats_avail = ["All"] + sorted(filtered["category"].unique().tolist())
            chosen_cat = st.selectbox("Filter by Category:", cats_avail)
            if chosen_cat != "All":
                filtered = filtered[filtered["category"] == chosen_cat]

        metric_cols = [
            c for c in [
                "question_id", "category", "agent", "status", "accuracy_score",
                "passed", "matched_concepts", "total_concepts", "precision",
                "recall", "f1_score", "quality_score", "response_time_seconds",
                "total_tokens_actual",
            ]
            if c in filtered.columns
        ]
        st.dataframe(filtered[metric_cols], width="stretch", hide_index=True)

    if perf_df is not None:
        st.subheader("Single-Agent Baseline (Default Agent)")
        baseline_cols = [
            c for c in [
                "question_id", "category", "model_used", "response_time_seconds",
                "total_tokens_actual", "accuracy_score", "f1_score", "quality_score",
            ]
            if c in perf_df.columns
        ]
        st.dataframe(perf_df[baseline_cols], width="stretch", hide_index=True)

# ---------------- TAB 4: SIDE-BY-SIDE RESPONSES ----------------
with tab_responses:
    if comp_df is None or comp_df.empty:
        if perf_df is not None:
            st.subheader("Single-Agent Question Responses")
            st.dataframe(
                perf_df[["question_id", "question", "expected_answer", "actual_answer"]],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No response data available.")
    else:
        q_ids = sorted(comp_df["question_id"].unique().tolist())
        q_labels = {
            qid: f"Q{qid}: {comp_df.loc[comp_df['question_id'] == qid, 'question'].iloc[0]}"
            for qid in q_ids
        }
        selected_qid = st.selectbox("Select Question to Inspect:", q_ids, format_func=lambda q: q_labels[q])
        q_rows = comp_df[comp_df["question_id"] == selected_qid]

        st.markdown(f"### {q_rows['question'].iloc[0]}")
        if "category" in q_rows.columns:
            st.caption(f"Category: **{q_rows['category'].iloc[0]}**")
        st.info(f"**Expected Reference Answer:** {q_rows['expected_answer'].iloc[0]}")

        agent_list = q_rows["agent"].tolist()
        resp_cols = st.columns(len(agent_list))
        for idx, (_, row) in enumerate(q_rows.iterrows()):
            with resp_cols[idx]:
                st.markdown(f"#### {row['agent']}")
                st.caption(f"Model: `{row.get('model_used', 'unknown')}` · Status: `{row.get('status', 'success')}`")
                m1, m2, m3 = st.columns(3)
                m1.metric("Accuracy", f"{row['accuracy_score']:.0%}")
                m2.metric("Latency", f"{row['response_time_seconds']:.2f}s")
                m3.metric("Tokens", int(row["total_tokens_actual"]))
                st.caption(
                    f"Precision: `{row['precision']:.3f}` · Recall: `{row['recall']:.3f}` · "
                    f"F1: `{row['f1_score']:.3f}` · Quality: `{row['quality_score']}/100`"
                )
                with st.container(border=True):
                    answer_text = str(row["answer"]) if pd.notna(row["answer"]) and str(row["answer"]).strip() else "_No answer returned._"
                    st.markdown(answer_text)

# ---------------- TAB 5: TOKEN & LATENCY ANALYSIS ----------------
with tab_tokens:
    target_df = comp_df if comp_df is not None else perf_df
    if target_df is not None:
        st.subheader("Actual vs. Estimated Token Usage")
        if "agent" in target_df.columns:
            tok_melt = target_df.groupby("agent", as_index=False)[
                ["input_tokens_actual", "output_tokens_actual", "total_tokens_estimated"]
            ].sum()
            io_melt = tok_melt.melt(
                id_vars="agent",
                value_vars=["input_tokens_actual", "output_tokens_actual"],
                var_name="Token Type",
                value_name="Tokens",
            )
            io_chart = (
                alt.Chart(io_melt)
                .mark_bar()
                .encode(
                    x=alt.X("agent:N", title="Agent"),
                    y=alt.Y("Tokens:Q", title="Total Tokens"),
                    color=alt.Color("Token Type:N", scale=alt.Scale(range=["#3b82f6", "#f59e0b"])),
                    tooltip=["agent:N", "Token Type:N", "Tokens:Q"],
                )
                .properties(height=320, title="Input vs Output Actual Tokens by Agent")
            )
            st.altair_chart(io_chart, width="stretch")

            st.dataframe(
                tok_melt.rename(
                    columns={
                        "agent": "Agent",
                        "input_tokens_actual": "Input Tokens (Actual)",
                        "output_tokens_actual": "Output Tokens (Actual)",
                        "total_tokens_estimated": "Word-Count Estimate",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

        st.subheader("Response Time per Question")
        if "agent" in target_df.columns:
            lat_q = (
                alt.Chart(target_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("question_id:O", title="Question ID"),
                    y=alt.Y("response_time_seconds:Q", title="Response Time (s)"),
                    color="agent:N",
                    tooltip=["agent:N", "question_id:O", alt.Tooltip("response_time_seconds:Q", format=".3f")],
                )
                .properties(height=320)
            )
            st.altair_chart(lat_q, width="stretch")
        else:
            st.bar_chart(target_df.set_index("question_id")[["response_time_seconds"]])

# ---------------- TAB 6: HISTORY & REPORTS ----------------
with tab_reports:
    st.subheader("Download Evaluation Reports")
    d1, d2, d3, d4 = st.columns(4)

    if perf_df is not None:
        d1.download_button(
            "Download Single-Agent CSV",
            data=perf_df.to_csv(index=False).encode("utf-8"),
            file_name="performance_results.csv",
            mime="text/csv",
            width="stretch",
        )
    if comp_df is not None:
        d2.download_button(
            "Download Comparison CSV",
            data=comp_df.to_csv(index=False).encode("utf-8"),
            file_name="agent_comparison.csv",
            mime="text/csv",
            width="stretch",
        )
    if summary_df is not None:
        d3.download_button(
            "Download Summary CSV",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="agent_comparison_summary.csv",
            mime="text/csv",
            width="stretch",
        )
    if os.path.exists("performance_report.pdf"):
        with open("performance_report.pdf", "rb") as pdf_f:
            d4.download_button(
                "Download PDF Report",
                data=pdf_f.read(),
                file_name="performance_report.pdf",
                mime="application/pdf",
                width="stretch",
            )

    if perf_df is not None:
        if st.button("Regenerate PDF Report from Current CSVs"):
            generate_report()
            st.success("Regenerated performance_report.pdf and summary charts!")
            st.rerun()

    st.divider()
    st.subheader("Evaluation Run History")
    if history_df is not None and not history_df.empty:
        st.dataframe(history_df.iloc[::-1], width="stretch", hide_index=True)
    else:
        st.info("No evaluation history recorded yet. Run `python main.py` to log a run.")
