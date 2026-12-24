"""
tests/test_pr2_core.py
Automated verification tests for PR 2 core logic:
- JSON code-fence stripping
- Pydantic retry loop with forced bad output (Task 5)
- Invoice math integrity validators within +/- 0.01 (Task 9)
- Story Chain placeholder image fallback (Task 8)
- CSV call logging (Task 10)

Run with: python -m unittest tests/test_pr2_core.py -v
"""

import os
import sys
import tempfile
import unittest
import pandas as pd
from pydantic import ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from llm_client import (
    create_placeholder_image,
    get_structured,
    log_call,
    safe_parse_json,
)
from schemas import Invoice, SentimentResult


class TestPR2Core(unittest.TestCase):
    def test_1_strip_json_code_fences(self):
        raw = '```json\n{"label": "positive", "confidence": 0.9, "reasons": ["great"]}\n```'
        parsed = safe_parse_json(raw)
        self.assertEqual(parsed["label"], "positive")

    def test_2_pydantic_retry_loop_recovers_from_bad_output(self):
        bad_then_good = [
            '{"label": "excited", "confidence": 2.5, "reasons": []}',  # invalid!
            '{"label": "positive", "confidence": 0.91, "reasons": ["Clear positive words"]}',
        ]
        res = get_structured(
            provider="groq",
            schema_model=SentimentResult,
            messages=[{"role": "user", "content": "Test"}],
            max_retries=3,
            mock_responses=bad_then_good,
        )
        self.assertIsNone(res["error"])
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(res["data"].label, "positive")

    def test_3_invoice_validator_accepts_valid_math(self):
        inv = Invoice(
            vendor="PixelCraft Studio",
            invoice_number="INV-101",
            date="2026-12-05",
            currency="usd",
            line_items=[
                {"description": "Design", "quantity": 2, "unit_price": 150.0, "line_total": 300.0},
                {"description": "Logo", "quantity": 1, "unit_price": 120.0, "line_total": 120.0},
            ],
            subtotal=420.0,
            tax=42.0,
            total=462.0,
        )
        self.assertEqual(inv.currency, "USD")

    def test_4_invoice_validator_flags_bad_math(self):
        with self.assertRaises(ValidationError):
            Invoice(
                vendor="QuickFix Electronics",
                invoice_number="QFE-9910",
                date="2026-12-20",
                currency="USD",
                line_items=[
                    {"description": "Cleaning", "quantity": 1, "unit_price": 45.0, "line_total": 45.0},
                    {"description": "Paste", "quantity": 1, "unit_price": 25.0, "line_total": 25.0},
                ],
                subtotal=70.0,
                tax=7.0,
                total=82.0,  # Should be 77.0 -> must fail validation!
            )

    def test_5_placeholder_image_fallback_creates_png(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = os.path.join(tmpdir, "fallback.png")
            create_placeholder_image(p, title="Test Scene", reason="Simulated timeout")
            self.assertTrue(os.path.isfile(p))
            self.assertGreater(os.path.getsize(p), 500)

    def test_6_calls_log_csv_append(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_p = os.path.join(tmpdir, "calls_log.csv")
            log_call("gemini", "gemini-3.5-flash-lite", task="test", input_tokens=100, output_tokens=50, latency_sec=0.8, log_path=csv_p)
            log_call("groq", "llama-3.3-70b-versatile", task="test", input_tokens=100, output_tokens=50, latency_sec=0.3, log_path=csv_p)
            df = pd.read_csv(csv_p)
            self.assertEqual(len(df), 2)
            self.assertEqual(list(df["provider"]), ["gemini", "groq"])


if __name__ == "__main__":
    unittest.main()
