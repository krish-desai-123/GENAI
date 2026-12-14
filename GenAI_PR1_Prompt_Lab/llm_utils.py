"""
llm_utils.py
Simple helper functions for calling the Gemini API, building prompts,
parsing tweet sentiment labels, and saving user feedback.

Author: Krish Desai (GRID: 10061)
Model checked on: 2026-12-14
"""

import csv
import json
import os
import re
import time
from datetime import datetime

from dotenv import load_dotenv

# Default free-tier Gemini model (checked on 2026-12-14)
DEFAULT_MODEL_ID = "gemini-3.5-flash-lite"
COMPARISON_MODEL_ID = "gemini-3.8-flash"
MODEL_CHECKED_DATE = "2026-12-14"

VALID_LABELS = ["negative", "neutral", "positive"]


def load_api_key():
    """Load GEMINI_API_KEY from .env without ever printing it."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and add your free key from aistudio.google.com/apikey."
        )
    return api_key


def get_model_id():
    """Return MODEL_ID from .env or fall back to the default model."""
    load_dotenv()
    model_id = os.getenv("MODEL_ID", "").strip()
    if model_id:
        return model_id
    return DEFAULT_MODEL_ID


def get_client():
    """Create and return a google-genai Client using the key from .env."""
    from google import genai

    api_key = load_api_key()
    return genai.Client(api_key=api_key)


def call_gemini(
    prompt,
    model_id=None,
    system_instruction=None,
    temperature=0.3,
    top_p=0.95,
    top_k=None,
    max_output_tokens=256,
    stop_sequences=None,
    seed=None,
):
    """
    Call Gemini and return a simple dictionary with text, token counts,
    latency in seconds, and any error message.
    """
    if not prompt or not str(prompt).strip():
        return {
            "text": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "latency_sec": 0.0,
            "model_id": model_id or get_model_id(),
            "error": "Prompt cannot be empty.",
        }

    from google.genai import types

    chosen_model = model_id or get_model_id()

    # Build config dictionary with only the parameters that were provided
    config_args = {
        "temperature": temperature,
        "top_p": top_p,
        "max_output_tokens": max_output_tokens,
    }
    if system_instruction:
        config_args["system_instruction"] = system_instruction
    if top_k is not None:
        config_args["top_k"] = top_k
    if stop_sequences:
        config_args["stop_sequences"] = stop_sequences
    if seed is not None:
        config_args["seed"] = seed

    start_time = time.time()
    try:
        client = get_client()
        config = types.GenerateContentConfig(**config_args)
        response = client.models.generate_content(
            model=chosen_model,
            contents=str(prompt),
            config=config,
        )
        latency = round(time.time() - start_time, 3)

        text = response.text.strip() if response.text else ""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", 0) or 0
        output_tokens = getattr(usage, "candidates_token_count", 0) or 0
        total_tokens = getattr(usage, "total_token_count", input_tokens + output_tokens) or 0

        return {
            "text": text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "latency_sec": latency,
            "model_id": chosen_model,
            "error": None,
        }
    except Exception as exc:
        latency = round(time.time() - start_time, 3)
        return {
            "text": "",
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "latency_sec": latency,
            "model_id": chosen_model,
            "error": str(exc),
        }


def build_tweet_prompt(tweet_text, technique="zero_shot", few_shot_examples=None):
    """
    Build a sentiment classification prompt for one of the 5 techniques:
    zero_shot, one_shot, few_shot, role_json, chain_of_thought.
    """
    clean_tweet = str(tweet_text).strip()

    if technique == "zero_shot":
        return (
            "Classify the sentiment of the following airline tweet as exactly one word: "
            "negative, neutral, or positive.\n\n"
            f"Tweet: {clean_tweet}\n"
            "Sentiment:"
        )

    if technique == "one_shot":
        return (
            "Classify the sentiment of an airline tweet as negative, neutral, or positive. "
            "Reply with only one word.\n\n"
            "Example:\n"
            "Tweet: @united my flight was delayed 4 hours and nobody gave us an update.\n"
            "Sentiment: negative\n\n"
            "Now classify this tweet:\n"
            f"Tweet: {clean_tweet}\n"
            "Sentiment:"
        )

    if technique == "few_shot":
        examples = few_shot_examples or [
            ("@USAirways lost my luggage again and customer service hung up on me.", "negative"),
            ("@SouthwestAir thanks for the super friendly crew and early landing!", "positive"),
            ("@JetBlue what time does check-in open at JFK terminal 5?", "neutral"),
            ("@united worst legroom and broken seat screen for a 5-hour flight.", "negative"),
            ("@VirginAmerica loved the smooth flight and great wifi today!", "positive"),
            ("@AmericanAir is flight 402 departing from gate B12?", "neutral"),
        ]
        lines = [
            "Classify the sentiment of each airline tweet as negative, neutral, or positive. "
            "Reply with only the label word.\n"
        ]
        for ex_text, ex_label in examples:
            lines.append(f"Tweet: {ex_text}\nSentiment: {ex_label}\n")
        lines.append(f"Tweet: {clean_tweet}\nSentiment:")
        return "\n".join(lines)

    if technique == "role_json":
        return (
            "You are a senior airline customer-experience analyst.\n"
            "Classify the sentiment of the tweet below into one of: negative, neutral, positive.\n"
            "Return ONLY a valid JSON object with two keys: \"label\" and \"reason\" (max 15 words).\n"
            "Do not add markdown code fences or extra text.\n\n"
            f"Tweet: {clean_tweet}"
        )

    if technique == "chain_of_thought":
        return (
            "Analyze the airline tweet step by step:\n"
            "1. Identify the main emotion or intent (complaint, question/info, or praise).\n"
            "2. Check for sarcasm or mixed feelings.\n"
            "3. On the final line, write exactly: Final Label: <negative|neutral|positive>\n\n"
            f"Tweet: {clean_tweet}"
        )

    raise ValueError(f"Unknown technique: {technique}")


def parse_sentiment_label(raw_output, technique="zero_shot"):
    """
    Extract a clean label ('negative', 'neutral', 'positive') from model output.
    Returns 'invalid' if no valid label can be found.
    """
    if not raw_output or not str(raw_output).strip():
        return "invalid"

    text = str(raw_output).strip()

    # For Role + JSON, try parsing JSON first
    if technique == "role_json":
        cleaned = text.replace("```json", "").replace("```", "").strip()
        try:
            data = json.loads(cleaned)
            label = str(data.get("label", "")).strip().lower()
            if label in VALID_LABELS:
                return label
        except Exception:
            pass

    # For Chain-of-Thought, look for "Final Label: <label>"
    if technique == "chain_of_thought":
        match = re.search(r"final\s*label\s*:\s*(negative|neutral|positive)", text, re.IGNORECASE)
        if match:
            return match.group(1).lower()

    # Fallback: check exact match or last matching sentiment word
    lower_text = text.lower()
    if lower_text in VALID_LABELS:
        return lower_text

    matches = re.findall(r"\b(negative|neutral|positive)\b", lower_text)
    if matches:
        return matches[-1]

    return "invalid"


def save_feedback_row(
    csv_path,
    technique,
    input_text,
    model_output,
    predicted_label,
    rating,
    reviewer="Krish Desai",
    comment="",
    model_id=None,
):
    """Append one feedback row to results/feedback.csv (creates header if missing)."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0

    fieldnames = [
        "timestamp",
        "reviewer",
        "model_id",
        "technique",
        "input_text",
        "predicted_label",
        "model_output",
        "rating",
        "comment",
    ]

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reviewer": str(reviewer).strip() or "Anonymous",
        "model_id": model_id or get_model_id(),
        "technique": technique,
        "input_text": str(input_text).strip(),
        "predicted_label": predicted_label,
        "model_output": str(model_output).strip(),
        "rating": rating,  # "positive" or "negative"
        "comment": str(comment).strip(),
    }

    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return row
