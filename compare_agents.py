import csv
import time
from agent import AGENT_PROFILES, run_profile_agent
from evaluator import (
    load_questions,
    calculate_metrics,
    calculate_accuracy_metrics,
    estimate_tokens,
)


def evaluate_profile(profile_name, item):
    """Run one agent profile on a benchmark question and compute all metrics."""
    result = run_profile_agent(profile_name, item["question"], raise_on_error=False)
    answer = result["answer"]
    expected = item["expected_answer"]

    metrics = calculate_metrics(answer, expected)
    acc_metrics = calculate_accuracy_metrics(
        answer,
        expected,
        key_concepts=item.get("key_concepts"),
    )

    est_in = estimate_tokens(item["question"])
    est_out = estimate_tokens(answer)
    cost_val = result.get("cost_usd")

    return {
        "question_id": item["id"],
        "category": item.get("category", "General"),
        "agent": profile_name,
        "model_used": result.get("model_used", "unknown"),
        "status": result.get("status", "success"),
        "error": result.get("error", ""),
        "question": item["question"],
        "expected_answer": expected,
        "answer": answer,
        "response_time_seconds": result["response_time_seconds"],
        "input_tokens_estimated": est_in,
        "output_tokens_estimated": est_out,
        "total_tokens_estimated": est_in + est_out,
        "input_tokens_actual": result["input_tokens"],
        "output_tokens_actual": result["output_tokens"],
        "total_tokens_actual": result["total_tokens"],
        "cost_usd": cost_val if cost_val is not None else "Unavailable",
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "accuracy_score": acc_metrics["accuracy_score"],
        "passed": acc_metrics["passed"],
        "quality_score": acc_metrics["quality_score"],
        "matched_concepts": acc_metrics["matched_concepts"],
        "total_concepts": acc_metrics["total_concepts"],
    }


def main():
    questions = load_questions()
    if not questions:
        print("No questions found in questions.json.")
        return

    results = []
    profile_names = list(AGENT_PROFILES.keys())

    for item in questions:
        for profile_name in profile_names:
            print(f"Running {profile_name} on Q{item['id']}...")
            row = evaluate_profile(profile_name, item)
            results.append(row)
            if row["status"] == "success":
                print(
                    f"  -> {row['response_time_seconds']}s | "
                    f"Tokens: {row['total_tokens_actual']} | "
                    f"Accuracy: {row['accuracy_score']:.2%} | "
                    f"F1: {row['f1_score']}"
                )
            else:
                print(f"  -> FAILED: {row['error']}")
            time.sleep(0.5)

    with open("agent_comparison.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\n--- Multi-Agent Comparison Summary ---")
    for profile_name in profile_names:
        agent_rows = [r for r in results if r["agent"] == profile_name]
        n = len(agent_rows)
        success_rate = sum(1 for r in agent_rows if r["status"] == "success") / n
        avg_time = sum(r["response_time_seconds"] for r in agent_rows) / n
        avg_acc = sum(r["accuracy_score"] for r in agent_rows) / n
        avg_f1 = sum(r["f1_score"] for r in agent_rows) / n
        total_actual = sum(r["total_tokens_actual"] for r in agent_rows)

        print(f"\n{profile_name}")
        print(f"  Success rate: {success_rate:.2%}")
        print(f"  Average response time: {avg_time:.4f} seconds")
        print(f"  Average accuracy: {avg_acc:.2%}")
        print(f"  Average F1 score: {avg_f1:.4f}")
        print(f"  Actual total tokens: {total_actual}")

    print("\nSaved detailed comparison to agent_comparison.csv")


if __name__ == "__main__":
    main()
