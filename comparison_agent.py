from datetime import datetime, timezone
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from evaluator import append_evaluation_history


def _save_bar_chart(series, title, ylabel, xlabel, filename, color="#2563eb", fmt="{:.2f}"):
    """Render a clean labeled bar chart and save it to disk."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars = ax.bar(series.index.astype(str), series.values, color=color, width=0.52, edgecolor="#1e293b", linewidth=0.6)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    max_val = max(series.values) if len(series) else 1
    ax.set_ylim(0, max(max_val * 1.18, 1e-6))

    for bar in bars:
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_val * 0.02,
            fmt.format(val),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)


def build_comparison_summary(df):
    """Aggregate per-agent metrics and compute transparent composite ranking."""
    df = df.copy()
    df["is_success"] = (df.get("status", "success") == "success").astype(int)

    summary = df.groupby("agent").agg(
        questions_evaluated=("question_id", "count"),
        success_rate=("is_success", "mean"),
        average_response_time=("response_time_seconds", "mean"),
        average_accuracy=("accuracy_score", "mean"),
        pass_rate=("passed", "mean"),
        average_precision=("precision", "mean"),
        average_recall=("recall", "mean"),
        average_f1=("f1_score", "mean"),
        average_quality_score=("quality_score", "mean"),
        actual_tokens=("total_tokens_actual", "sum"),
        avg_tokens_per_question=("total_tokens_actual", "mean"),
        estimated_tokens=("total_tokens_estimated", "sum"),
    )

    summary["failure_rate"] = 1.0 - summary["success_rate"]

    # Cost aggregation per agent (only if numeric cost exists)
    costs = {}
    for agent_name, group in df.groupby("agent"):
        numeric = pd.to_numeric(group["cost_usd"], errors="coerce").dropna()
        costs[agent_name] = round(float(numeric.sum()), 6) if not numeric.empty else "Unavailable"
    summary["total_cost_usd"] = summary.index.map(costs)

    # Transparent Ranking Formula (0-100):
    # 45% Concept Accuracy + 20% Quality Score + 15% Speed Efficiency + 10% Token Efficiency + 10% Reliability
    positive_times = summary.loc[summary["average_response_time"] > 0, "average_response_time"]
    min_time = float(positive_times.min()) if not positive_times.empty else 1.0

    positive_tokens = summary.loc[summary["avg_tokens_per_question"] > 0, "avg_tokens_per_question"]
    min_tokens = float(positive_tokens.min()) if not positive_tokens.empty else 1.0

    speed_scores = summary["average_response_time"].apply(
        lambda t: (min_time / t) * 100 if t > 0 else 0.0
    )
    token_scores = summary["avg_tokens_per_question"].apply(
        lambda tok: (min_tokens / tok) * 100 if tok > 0 else 0.0
    )

    summary["overall_score"] = (
        0.45 * (summary["average_accuracy"] * 100)
        + 0.20 * summary["average_quality_score"]
        + 0.15 * speed_scores
        + 0.10 * token_scores
        + 0.10 * (summary["success_rate"] * 100)
    ).round(2)

    summary = summary.sort_values("overall_score", ascending=False)
    summary["rank"] = range(1, len(summary) + 1)
    return summary


def main():
    df = pd.read_csv("agent_comparison.csv")
    summary = build_comparison_summary(df)

    print("\n--- Multi-Agent Comparison & Ranking Summary ---")
    cols_to_print = [
        "rank",
        "overall_score",
        "average_accuracy",
        "average_f1",
        "average_response_time",
        "actual_tokens",
        "success_rate",
    ]
    print(summary[cols_to_print].round(4))

    _save_bar_chart(
        summary["average_response_time"],
        "Average Response Time by Agent",
        "Response Time (seconds)",
        "Agent",
        "agent_response_comparison.png",
        color="#0284c7",
        fmt="{:.2f}s",
    )

    _save_bar_chart(
        summary["average_f1"],
        "Average Word-Level F1 Score by Agent",
        "F1 Score",
        "Agent",
        "agent_f1_comparison.png",
        color="#7c3aed",
        fmt="{:.3f}",
    )

    _save_bar_chart(
        summary["actual_tokens"],
        "Actual Total Token Consumption by Agent",
        "Total Actual Tokens",
        "Agent",
        "agent_token_comparison.png",
        color="#d97706",
        fmt="{:.0f}",
    )

    _save_bar_chart(
        summary["average_accuracy"] * 100,
        "Concept Accuracy (%) by Agent",
        "Accuracy (%)",
        "Agent",
        "accuracy_score.png",
        color="#059669",
        fmt="{:.1f}%",
    )

    summary.to_csv("agent_comparison_summary.csv")

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    for agent_name, row in summary.iterrows():
        agent_models = df.loc[df["agent"] == agent_name, "model_used"].dropna().unique()
        model_label = ", ".join(map(str, agent_models[:2])) if len(agent_models) else "unknown"
        append_evaluation_history({
            "timestamp_utc": timestamp,
            "run_type": "multi_agent_comparison",
            "agent": agent_name,
            "model_used": model_label,
            "questions_evaluated": int(row["questions_evaluated"]),
            "success_rate": round(float(row["success_rate"]), 4),
            "avg_response_time_s": round(float(row["average_response_time"]), 4),
            "avg_accuracy": round(float(row["average_accuracy"]), 4),
            "pass_rate": round(float(row["pass_rate"]), 4),
            "avg_f1": round(float(row["average_f1"]), 4),
            "avg_quality_score": round(float(row["average_quality_score"]), 2),
            "total_tokens_actual": int(row["actual_tokens"]),
            "total_cost_usd": row["total_cost_usd"],
        })

    print("\nComparison charts, agent_comparison_summary.csv, and history updated.")


if __name__ == "__main__":
    main()
