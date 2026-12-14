"""
tests/test_robustness.py
Task 7 — 8 Robustness Tests for Prompt Lab (llm_utils.py & feedback storage)

Run with: python -m unittest tests/test_robustness.py -v
"""

import os
import sys
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from llm_utils import (
    build_tweet_prompt,
    call_gemini,
    parse_sentiment_label,
    save_feedback_row,
)


class TestPromptLabRobustness(unittest.TestCase):
    """8 robustness tests covering edge cases, invalid inputs, and CSV logging."""

    def test_1_empty_prompt_rejected_gracefully(self):
        res = call_gemini("")
        self.assertIsNotNone(res["error"])
        self.assertEqual(res["text"], "")

    def test_2_whitespace_only_prompt_rejected(self):
        res = call_gemini("     \n\t   ")
        self.assertIsNotNone(res["error"])
        self.assertEqual(res["total_tokens"], 0)

    def test_3_unknown_technique_raises_value_error(self):
        with self.assertRaises(ValueError):
            build_tweet_prompt("@united hello", technique="nonexistent_technique")

    def test_4_malformed_json_fallback_parsing(self):
        broken_json = '{"label": "neutral", "reason": "asking about gate'  # missing closing brace
        self.assertEqual(parse_sentiment_label(broken_json, technique="role_json"), "neutral")

    def test_5_markdown_fenced_json_parsing(self):
        fenced = '```json\n{"label": "positive", "reason": "Great crew!"}\n```'
        self.assertEqual(parse_sentiment_label(fenced, technique="role_json"), "positive")

    def test_6_gibberish_output_returns_invalid(self):
        self.assertEqual(parse_sentiment_label("I am not sure about this.", technique="zero_shot"), "invalid")

    def test_7_emojis_urls_and_long_tweet_handled(self):
        noisy_tweet = "@united 😡✈️ delayed AGAIN!! http://t.co/abc123 " + ("very long complaint " * 40)
        prompt = build_tweet_prompt(noisy_tweet, technique="few_shot")
        self.assertIn("http://t.co/abc123", prompt)
        self.assertIn("😡✈️", prompt)

    def test_8_feedback_csv_persistence_and_append(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = os.path.join(tmpdir, "feedback.csv")
            save_feedback_row(
                csv_path=csv_file,
                technique="zero_shot",
                input_text="@SouthwestAir loved the flight!",
                model_output="positive",
                predicted_label="positive",
                rating="positive",
                reviewer="Krish Desai",
                comment="Spot on",
                model_id="gemini-3.5-flash-lite",
            )
            save_feedback_row(
                csv_path=csv_file,
                technique="role_json",
                input_text="@united flight cancelled.",
                model_output='{"label": "negative", "reason": "Cancellation"}',
                predicted_label="negative",
                rating="negative",
                reviewer="Classmate 1",
                comment="Reason was too short",
                model_id="gemini-3.5-flash-lite",
            )
            df = pd.read_csv(csv_file)
            self.assertEqual(len(df), 2)
            self.assertEqual(list(df["rating"]), ["positive", "negative"])


if __name__ == "__main__":
    unittest.main()
