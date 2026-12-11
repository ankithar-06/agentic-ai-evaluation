import unittest
from unittest.mock import Mock, patch
import pandas as pd

import agent
from comparison_agent import build_comparison_summary
from evaluator import (
    calculate_accuracy_metrics,
    calculate_metrics,
    estimate_tokens,
    load_questions,
)


class TestEvaluator(unittest.TestCase):

    def test_identical_answers(self):
        metrics = calculate_metrics(
            "Python is a programming language",
            "Python is a programming language",
        )
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1_score"], 1.0)

    def test_no_matching_words(self):
        metrics = calculate_metrics(
            "apples oranges",
            "cars trains",
        )
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1_score"], 0.0)

    def test_partial_match(self):
        metrics = calculate_metrics(
            "Python language",
            "Python is a programming language",
        )
        self.assertGreater(metrics["precision"], 0.0)
        self.assertGreater(metrics["recall"], 0.0)
        self.assertGreater(metrics["f1_score"], 0.0)
        self.assertLess(metrics["f1_score"], 1.0)

    def test_empty_answers(self):
        metrics = calculate_metrics("", "expected answer")
        self.assertEqual(metrics["f1_score"], 0.0)

    def test_token_estimate(self):
        self.assertEqual(
            estimate_tokens("Python is easy to learn"),
            5,
        )

    def test_accuracy_metrics_with_key_concepts(self):
        acc = calculate_accuracy_metrics(
            "Deep learning is a subset of machine learning using neural networks with many layers.",
            "Deep learning is a subset of machine learning that uses neural networks with multiple layers.",
            key_concepts=["machine learning", "neural network", "layer"],
        )
        self.assertEqual(acc["accuracy_score"], 1.0)
        self.assertEqual(acc["passed"], 1)
        self.assertEqual(acc["matched_concepts"], 3)
        self.assertGreater(acc["quality_score"], 50.0)

    def test_accuracy_metrics_empty_answer(self):
        acc = calculate_accuracy_metrics(
            "",
            "Python is a programming language.",
            key_concepts=["programming language", "syntax"],
        )
        self.assertEqual(acc["accuracy_score"], 0.0)
        self.assertEqual(acc["passed"], 0)
        self.assertEqual(acc["quality_score"], 0.0)

    def test_load_questions_schema(self):
        questions = load_questions()
        self.assertGreaterEqual(len(questions), 5)
        for q in questions:
            self.assertIn("id", q)
            self.assertIn("question", q)
            self.assertIn("expected_answer", q)
            self.assertIn("category", q)
            self.assertIn("key_concepts", q)

    @patch("agent.get_api_config", return_value=("fake-key", "openrouter/free"))
    @patch("agent.requests.post")
    def test_run_agent_success_mocked(self, mock_post, _mock_cfg):
        mock_resp = Mock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "model": "test-model:free",
            "choices": [{"message": {"content": "AI simulates human intelligence."}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16, "cost": 0.0},
        }
        mock_post.return_value = mock_resp

        res = agent.run_agent("What is AI?", max_retries=0)
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["model_used"], "test-model:free")
        self.assertEqual(res["total_tokens"], 16)
        self.assertEqual(res["cost_usd"], 0.0)

    @patch("agent.get_api_config", return_value=(None, "openrouter/free"))
    def test_run_agent_missing_key_graceful(self, _mock_cfg):
        res = agent.run_agent("What is AI?", raise_on_error=False)
        self.assertEqual(res["status"], "failed")
        self.assertIn("OPENROUTER_API_KEY", res["error"])

    @patch("agent.get_api_config", return_value=("fake-key", "openrouter/free"))
    @patch("agent.requests.post")
    def test_run_agent_api_error_graceful(self, mock_post, _mock_cfg):
        mock_resp = Mock()
        mock_resp.status_code = 500
        mock_resp.text = "Internal server error"
        mock_post.return_value = mock_resp

        res = agent.run_agent("What is AI?", max_retries=0, raise_on_error=False)
        self.assertEqual(res["status"], "failed")
        self.assertIn("500", res["error"])

    def test_comparison_summary_ranking(self):
        df = pd.DataFrame([
            {
                "question_id": 1,
                "agent": "Agent Fast",
                "status": "success",
                "response_time_seconds": 1.0,
                "accuracy_score": 1.0,
                "passed": 1,
                "precision": 0.5,
                "recall": 0.9,
                "f1_score": 0.64,
                "quality_score": 90.0,
                "total_tokens_actual": 50,
                "total_tokens_estimated": 30,
                "cost_usd": "Unavailable",
            },
            {
                "question_id": 1,
                "agent": "Agent Slow",
                "status": "success",
                "response_time_seconds": 5.0,
                "accuracy_score": 0.5,
                "passed": 0,
                "precision": 0.2,
                "recall": 0.5,
                "f1_score": 0.28,
                "quality_score": 45.0,
                "total_tokens_actual": 200,
                "total_tokens_estimated": 120,
                "cost_usd": "Unavailable",
            },
        ])
        summary = build_comparison_summary(df)
        self.assertEqual(summary.index[0], "Agent Fast")
        self.assertEqual(int(summary.loc["Agent Fast", "rank"]), 1)
        self.assertEqual(summary.loc["Agent Fast", "total_cost_usd"], "Unavailable")


if __name__ == "__main__":
    unittest.main()
