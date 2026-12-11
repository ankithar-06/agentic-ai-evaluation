import os
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


def _plot_question_bar(ax, x_labels, values, title, ylabel, color, fmt="{:.2f}"):
    bars = ax.bar(x_labels, values, color=color, width=0.55, edgecolor="#1e293b", linewidth=0.6)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Question ID", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    max_val = max(values) if len(values) else 1
    ax.set_ylim(0, max(max_val * 1.18, 1e-6))
    for bar in bars:
        val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_val * 0.02,
            fmt.format(val),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


def generate_report():
    if not os.path.exists("performance_results.csv"):
        raise FileNotFoundError("performance_results.csv not found. Run evaluator.py first.")

    df = pd.read_csv("performance_results.csv")

    total_questions = len(df)
    avg_time = df["response_time_seconds"].mean()
    avg_f1 = df["f1_score"].mean() * 100
    avg_accuracy = df["accuracy_score"].mean() * 100 if "accuracy_score" in df.columns else None
    pass_rate = df["passed"].mean() * 100 if "passed" in df.columns else None
    avg_quality = df["quality_score"].mean() if "quality_score" in df.columns else None

    token_col = "total_tokens_actual" if "total_tokens_actual" in df.columns else "total_tokens_estimated"
    total_tokens = int(df[token_col].sum())
    est_tokens = int(df["total_tokens_estimated"].sum()) if "total_tokens_estimated" in df.columns else total_tokens

    if "status" in df.columns:
        success_rate = (df["status"] == "success").mean() * 100
    else:
        success_rate = 100.0

    models_used = (
        ", ".join(map(str, df["model_used"].dropna().unique()))
        if "model_used" in df.columns
        else "OpenRouter LLM"
    )

    print("\n--- AI Agent Performance Report ---")
    print(f"Questions evaluated: {total_questions}")
    print(f"Model(s): {models_used}")
    print(f"Success rate: {success_rate:.1f}%")
    print(f"Average response time: {avg_time:.4f} seconds")
    if avg_accuracy is not None:
        print(f"Average concept accuracy: {avg_accuracy:.2f}% (Pass rate: {pass_rate:.1f}%)")
    print(f"Average F1 score: {avg_f1:.2f}%")
    print(f"Actual total tokens: {total_tokens} (Estimated word count: {est_tokens})")

    q_labels = df["question_id"].astype(str).tolist()

    with PdfPages("performance_report.pdf") as pdf:
        # Page 1: Executive Summary
        fig = plt.figure(figsize=(9.5, 5.5))
        plt.axis("off")

        acc_line = (
            f"Average Concept Accuracy: {avg_accuracy:.2f}%  |  Question Pass Rate (>=60%): {pass_rate:.1f}%\n"
            if avg_accuracy is not None
            else ""
        )
        qual_line = f"Average Quality Score: {avg_quality:.2f} / 100\n" if avg_quality is not None else ""

        wrapped_models = textwrap.fill(models_used, width=56, subsequent_indent=" " * 19)

        summary_text = (
            "AGENTIC AI EVALUATION PLATFORM - PERFORMANCE REPORT\n"
            + "=" * 62
            + "\n\n"
            f"Model(s) Evaluated: {wrapped_models}\n"
            f"Questions Evaluated: {total_questions}\n"
            f"Reliability (Success Rate): {success_rate:.1f}%\n"
            f"Average Response Time: {avg_time:.4f} seconds\n"
            f"{acc_line}"
            f"Average Word-Level F1 Score: {avg_f1:.2f}%\n"
            f"{qual_line}"
            f"Actual Total Tokens Used: {total_tokens} (Word-Count Estimate: {est_tokens})\n\n"
            "Evaluation Methodology:\n"
            "- Live LLM responses collected via OpenRouter API with perf_counter latency.\n"
            "- Actual prompt/completion/total tokens recorded directly from API usage.\n"
            "- Concept Accuracy checks coverage of core domain concepts per question.\n"
            "- Word-level Precision/Recall/F1 provides a lexical overlap baseline.\n"
            "- Multi-agent comparison evaluates Concise, Detailed, and Structured agents."
        )

        plt.text(0.05, 0.92, summary_text, fontsize=10, verticalalignment="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Response time chart
        fig, ax = plt.subplots(figsize=(9, 5))
        _plot_question_bar(
            ax,
            q_labels,
            df["response_time_seconds"].tolist(),
            "AI Agent Response Time by Question",
            "Seconds",
            "#0284c7",
            fmt="{:.2f}s",
        )
        plt.tight_layout()
        pdf.savefig(fig)
        plt.savefig("response_time.png", dpi=150)
        plt.close(fig)

        # Page 3: Accuracy & F1 score chart
        fig, ax = plt.subplots(figsize=(9, 5))
        if "accuracy_score" in df.columns:
            x = range(len(q_labels))
            width = 0.36
            b1 = ax.bar(
                [i - width / 2 for i in x],
                (df["accuracy_score"] * 100).tolist(),
                width=width,
                label="Concept Accuracy (%)",
                color="#059669",
            )
            b2 = ax.bar(
                [i + width / 2 for i in x],
                (df["f1_score"] * 100).tolist(),
                width=width,
                label="Word-Level F1 (%)",
                color="#7c3aed",
            )
            ax.set_xticks(list(x))
            ax.set_xticklabels(q_labels)
            ax.set_title("Concept Accuracy vs Word-Level F1 Score by Question", fontsize=13, fontweight="bold")
            ax.set_xlabel("Question ID")
            ax.set_ylabel("Score (%)")
            ax.set_ylim(0, 115)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.legend()
            for bar in list(b1) + list(b2):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", fontsize=8)
        else:
            _plot_question_bar(
                ax,
                q_labels,
                (df["f1_score"] * 100).tolist(),
                "AI Agent Word-Level F1 Score",
                "F1 Score (%)",
                "#7c3aed",
                fmt="{:.1f}%",
            )
            ax.set_ylim(0, 105)
        plt.tight_layout()
        pdf.savefig(fig)
        plt.savefig("f1_score.png", dpi=150)
        plt.close(fig)

        # Page 4: Actual token consumption chart
        fig, ax = plt.subplots(figsize=(9, 5))
        _plot_question_bar(
            ax,
            q_labels,
            df[token_col].tolist(),
            "Actual Token Consumption by Question",
            "Actual Tokens",
            "#d97706",
            fmt="{:.0f}",
        )
        plt.tight_layout()
        pdf.savefig(fig)
        plt.savefig("token_consumption.png", dpi=150)
        plt.close(fig)

        # Page 5: Multi-agent comparison summary (if available)
        if os.path.exists("agent_comparison_summary.csv"):
            comp_df = pd.read_csv("agent_comparison_summary.csv")
            fig, ax = plt.subplots(figsize=(9.5, 4.8))
            ax.axis("off")
            ax.set_title("Multi-Agent Comparison & Ranking Summary", fontsize=13, fontweight="bold", pad=12)

            display_cols = [
                c for c in [
                    "rank",
                    "agent",
                    "overall_score",
                    "average_accuracy",
                    "average_f1",
                    "average_response_time",
                    "actual_tokens",
                    "success_rate",
                ]
                if c in comp_df.columns
            ]
            table_df = comp_df[display_cols].copy()
            if "average_accuracy" in table_df.columns:
                table_df["average_accuracy"] = (table_df["average_accuracy"] * 100).map("{:.1f}%".format)
            if "average_f1" in table_df.columns:
                table_df["average_f1"] = table_df["average_f1"].map("{:.3f}".format)
            if "average_response_time" in table_df.columns:
                table_df["average_response_time"] = table_df["average_response_time"].map("{:.2f}s".format)
            if "success_rate" in table_df.columns:
                table_df["success_rate"] = (table_df["success_rate"] * 100).map("{:.0f}%".format)

            table = ax.table(
                cellText=table_df.values,
                colLabels=table_df.columns,
                cellLoc="center",
                loc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1.1, 1.6)
            plt.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    print("\nReport generated successfully!")
    print("Created: performance_report.pdf, response_time.png, f1_score.png, token_consumption.png")


if __name__ == "__main__":
    generate_report()
