import csv
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from agent import run_agent

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "to", "for", "and", "or", "that", "this", "with",
    "by", "as", "its", "it", "from", "can", "into", "their", "they",
    "normally", "known", "uses", "enables", "system", "systems",
}

HISTORY_FILE = "evaluation_history.csv"


def load_questions(filepath="questions.json"):
    """Load evaluation questions from JSON."""
    with open(filepath, "r", encoding="utf-8") as file:
        return json.load(file)


def tokenize(text):
    """Convert text to lowercase word tokens."""
    return re.findall(r"\b\w+\b", (text or "").lower())


def extract_keywords(text):
    """Return lowercase word tokens excluding common stopwords."""
    return [tok for tok in tokenize(text) if tok not in STOPWORDS]


def calculate_metrics(actual, expected):
    """Calculate baseline word-level precision, recall and F1."""
    actual_tokens = tokenize(actual)
    expected_tokens = tokenize(expected)

    if not actual_tokens or not expected_tokens:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
        }

    actual_counts = Counter(actual_tokens)
    expected_counts = Counter(expected_tokens)

    common = sum((actual_counts & expected_counts).values())

    precision = common / len(actual_tokens)
    recall = common / len(expected_tokens)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def _concept_present(concept, actual_lower, actual_tokens):
    """Check whether a key concept (or close morphological variant) is present."""
    concept_lower = concept.lower().strip()
    if not concept_lower:
        return False

    # Direct phrase or prefix match on word boundaries (handles plurals/inflections)
    if re.search(rf"\b{re.escape(concept_lower)}\w*", actual_lower):
        return True

    # Handle multi-word concepts where words appear nearby or stemmed (e.g. neural networks)
    concept_words = tokenize(concept_lower)
    if len(concept_words) > 1:
        return all(
            any(tok.startswith(w[:5]) if len(w) >= 5 else tok == w for tok in actual_tokens)
            for w in concept_words
        )

    if len(concept_lower) >= 5:
        prefix = concept_lower[:5]
        return any(tok.startswith(prefix) for tok in actual_tokens)

    return concept_lower in actual_tokens


def calculate_accuracy_metrics(actual, expected, key_concepts=None):
    """
    Calculate concept-coverage accuracy, pass/fail flag, and transparent quality score.

    Quality score (0-100) formula:
      60% Concept Accuracy + 25% Word Recall + 15% Conciseness Factor
    """
    actual_lower = (actual or "").lower()
    actual_tokens = tokenize(actual)
    expected_tokens = tokenize(expected)

    if not actual_tokens:
        return {
            "accuracy_score": 0.0,
            "passed": 0,
            "quality_score": 0.0,
            "matched_concepts": 0,
            "total_concepts": len(key_concepts) if key_concepts else len(extract_keywords(expected)),
        }

    base_metrics = calculate_metrics(actual, expected)

    if key_concepts:
        concepts = [c for c in key_concepts if c and c.strip()]
    else:
        concepts = list(dict.fromkeys(extract_keywords(expected)))

    if not concepts:
        accuracy = base_metrics["recall"]
        matched = 0
        total = 0
    else:
        matched = sum(
            1 for c in concepts if _concept_present(c, actual_lower, actual_tokens)
        )
        total = len(concepts)
        accuracy = matched / total

    passed = 1 if accuracy >= 0.6 else 0

    # Reward answers that stay reasonably concise (~3x expected length = 1.0)
    target_len = max(len(expected_tokens) * 3, 15)
    conciseness = min(1.0, target_len / max(len(actual_tokens), 1)) if accuracy > 0 else 0.0

    quality = (
        0.60 * accuracy
        + 0.25 * base_metrics["recall"]
        + 0.15 * conciseness
    ) * 100

    return {
        "accuracy_score": round(accuracy, 4),
        "passed": passed,
        "quality_score": round(quality, 2),
        "matched_concepts": matched,
        "total_concepts": total,
    }


def estimate_tokens(text):
    """Rough word-count estimate, not an actual token count."""
    return len(tokenize(text))


def append_evaluation_history(summary_row, history_file=HISTORY_FILE):
    """Append a summary run record to evaluation_history.csv."""
    file_exists = os.path.exists(history_file) and os.path.getsize(history_file) > 0
    with open(history_file, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(summary_row)


def run_evaluation():
    questions = load_questions()
    results = []

    if not questions:
        print("No questions found in questions.json.")
        return

    for item in questions:
        print(f"\nEvaluating question {item['id']} ({item.get('category', 'General')})...")

        result = run_agent(item["question"], raise_on_error=False)
        actual_answer = result["answer"]
        status = result.get("status", "success")

        metrics = calculate_metrics(actual_answer, item["expected_answer"])
        acc_metrics = calculate_accuracy_metrics(
            actual_answer,
            item["expected_answer"],
            key_concepts=item.get("key_concepts"),
        )

        input_tokens = result["input_tokens"]
        output_tokens = result["output_tokens"]
        total_tokens = result["total_tokens"]

        estimated_input = estimate_tokens(item["question"])
        estimated_output = estimate_tokens(actual_answer)

        cost_val = result.get("cost_usd")
        cost_display = cost_val if cost_val is not None else "Unavailable"

        results.append({
            "question_id": item["id"],
            "category": item.get("category", "General"),
            "question": item["question"],
            "expected_answer": item["expected_answer"],
            "actual_answer": actual_answer,
            "model_used": result.get("model_used", "unknown"),
            "status": status,
            "error": result.get("error", ""),
            "response_time_seconds": result["response_time_seconds"],
            "input_tokens_estimated": estimated_input,
            "output_tokens_estimated": estimated_output,
            "total_tokens_estimated": estimated_input + estimated_output,
            "input_tokens_actual": input_tokens,
            "output_tokens_actual": output_tokens,
            "total_tokens_actual": total_tokens,
            "cost_usd": cost_display,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "accuracy_score": acc_metrics["accuracy_score"],
            "passed": acc_metrics["passed"],
            "quality_score": acc_metrics["quality_score"],
            "matched_concepts": acc_metrics["matched_concepts"],
            "total_concepts": acc_metrics["total_concepts"],
        })

        if status == "success":
            print(f"Answer received ({result.get('model_used')}).")
            print(f"Response time: {result['response_time_seconds']} s | Actual tokens: {total_tokens}")
            print(
                f"Accuracy: {acc_metrics['accuracy_score']:.2%} | "
                f"F1: {metrics['f1_score']} | Quality: {acc_metrics['quality_score']}/100"
            )
        else:
            print(f"Question {item['id']} failed: {result.get('error')}")

    with open("performance_results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    success_rows = [r for r in results if r["status"] == "success"]
    total_count = len(results)
    success_rate = len(success_rows) / total_count
    failure_rate = 1.0 - success_rate

    average_time = sum(r["response_time_seconds"] for r in results) / total_count
    average_f1 = sum(r["f1_score"] for r in results) / total_count
    average_accuracy = sum(r["accuracy_score"] for r in results) / total_count
    pass_rate = sum(r["passed"] for r in results) / total_count
    average_quality = sum(r["quality_score"] for r in results) / total_count
    total_actual_tokens = sum(r["total_tokens_actual"] for r in results)

    numeric_costs = [
        float(r["cost_usd"]) for r in results
        if isinstance(r["cost_usd"], (int, float))
    ]
    total_cost = round(sum(numeric_costs), 6) if numeric_costs else "Unavailable"

    append_evaluation_history({
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "run_type": "single_agent",
        "agent": "Default Agent",
        "model_used": results[0]["model_used"],
        "questions_evaluated": total_count,
        "success_rate": round(success_rate, 4),
        "avg_response_time_s": round(average_time, 4),
        "avg_accuracy": round(average_accuracy, 4),
        "pass_rate": round(pass_rate, 4),
        "avg_f1": round(average_f1, 4),
        "avg_quality_score": round(average_quality, 2),
        "total_tokens_actual": total_actual_tokens,
        "total_cost_usd": total_cost,
    })

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Questions evaluated: {total_count}")
    print(f"Reliability (Success Rate): {success_rate:.2%} (Failure Rate: {failure_rate:.2%})")
    print(f"Average response time: {average_time:.4f} seconds")
    print(f"Average concept accuracy: {average_accuracy:.2%} (Pass rate: {pass_rate:.2%})")
    print(f"Average F1 score: {average_f1:.4f}")
    print(f"Average quality score: {average_quality:.2f}/100")
    print(f"Actual total tokens: {total_actual_tokens}")
    print(f"Total Cost (USD): {total_cost}")
    print("\nResults saved to performance_results.csv and evaluation_history.csv")


if __name__ == "__main__":
    run_evaluation()
