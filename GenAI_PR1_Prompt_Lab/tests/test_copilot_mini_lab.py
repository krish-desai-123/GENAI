"""
tests/test_copilot_mini_lab.py
Task 6 — GitHub Copilot Mini-Lab (3 Unit Tests)

Tests our simple tweet label parser and prompt builder in llm_utils.py.
Run with: python -m unittest tests/test_copilot_mini_lab.py -v
"""

import os
import sys
import unittest

# Allow importing llm_utils from the project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from llm_utils import build_tweet_prompt, parse_sentiment_label


class TestCopilotMiniLab(unittest.TestCase):
    """3 unit tests verifying sentiment parsing and prompt building."""

    def test_1_json_output_parsing(self):
        raw = '{"label": "negative", "reason": "Flight was delayed 4 hours."}'
        self.assertEqual(parse_sentiment_label(raw, technique="role_json"), "negative")

    def test_2_chain_of_thought_parsing(self):
        raw = (
            "1. The passenger thanks the crew for great service.\n"
            "2. No sarcasm detected.\n"
            "Final Label: positive"
        )
        self.assertEqual(parse_sentiment_label(raw, technique="chain_of_thought"), "positive")

    def test_3_zero_shot_prompt_contains_tweet(self):
        tweet = "@JetBlue when does boarding start?"
        prompt = build_tweet_prompt(tweet, technique="zero_shot")
        self.assertIn(tweet, prompt)
        self.assertIn("negative, neutral, or positive", prompt)


if __name__ == "__main__":
    unittest.main()
