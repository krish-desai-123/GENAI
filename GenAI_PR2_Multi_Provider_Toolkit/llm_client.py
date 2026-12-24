"""
llm_client.py
Unified multi-provider LLM, Vision, Structured Output & Image Generation client
for PR 2: Multi-Provider AI Toolkit.

Supports:
- Gemini (free tier via OpenAI-compatible endpoint + native google-genai JSON schema mode)
- Groq   (free tier via OpenAI-compatible endpoint https://api.groq.com/openai/v1)
- OpenAI (optional, if OPENAI_API_KEY is set)
- Cloudflare Workers AI (free daily tier for FLUX.1 schnell image generation)

Author: Krish Desai (GRID: 10061)
Models verified on: 2026-12-23
"""

import base64
import csv
import io
import json
import os
import re
import time
from datetime import datetime

import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from pydantic import ValidationError

load_dotenv()

MODEL_CHECKED_DATE = "2026-12-23"

PROVIDER_CONFIG = {
    "gemini": {
        "api_key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "vision_model_env": "GEMINI_VISION_MODEL",
        "default_model": "gemini-3.5-flash-lite",
        "default_vision_model": "gemini-3.5-flash-lite",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        # Paid reference rates ($ per 1M tokens) for cost estimation; free tier = $0
        "in_price_per_1m": 0.15,
        "out_price_per_1m": 0.60,
    },
    "groq": {
        "api_key_env": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "vision_model_env": "GROQ_VISION_MODEL",
        "default_model": "llama-3.3-70b-versatile",
        "default_vision_model": "qwen/qwen3.8-27b",
        "base_url": "https://api.groq.com/openai/v1",
        "in_price_per_1m": 0.59,
        "out_price_per_1m": 0.79,
    },
    "openai": {
        "api_key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "vision_model_env": "OPENAI_MODEL",
        "default_model": "gpt-5-mini",
        "default_vision_model": "gpt-5-mini",
        "base_url": None,
        "in_price_per_1m": 0.25,
        "out_price_per_1m": 2.00,
    },
}

DEFAULT_LOG_PATH = os.path.join("results", "calls_log.csv")


def get_provider_key(provider):
    """Safely load a provider API key from .env (never prints the key)."""
    load_dotenv()
    cfg = PROVIDER_CONFIG.get(provider.lower())
    if not cfg:
        raise ValueError(f"Unsupported provider: {provider}")
    key = os.getenv(cfg["api_key_env"], "").strip()
    if not key or key.startswith("your_"):
        raise ValueError(
            f"Missing {cfg['api_key_env']} in .env. Copy .env.example to .env and add your key."
        )
    return key


def get_provider_model(provider, vision=False):
    """Return the configured model ID for a provider from .env or defaults."""
    load_dotenv()
    cfg = PROVIDER_CONFIG[provider.lower()]
    env_name = cfg["vision_model_env"] if vision else cfg["model_env"]
    default_val = cfg["default_vision_model"] if vision else cfg["default_model"]
    return os.getenv(env_name, "").strip() or default_val


def get_openai_compatible_client(provider):
    """Create an OpenAI SDK client pointed at Gemini, Groq, or OpenAI."""
    from openai import OpenAI

    p = provider.lower()
    cfg = PROVIDER_CONFIG[p]
    api_key = get_provider_key(p)
    if cfg["base_url"]:
        return OpenAI(api_key=api_key, base_url=cfg["base_url"])
    return OpenAI(api_key=api_key)


def estimate_cost_usd(provider, input_tokens, output_tokens):
    """Estimate paid-tier reference cost in USD (free tier costs $0.00)."""
    cfg = PROVIDER_CONFIG.get(provider.lower(), {})
    in_cost = (input_tokens / 1_000_000) * cfg.get("in_price_per_1m", 0.0)
    out_cost = (output_tokens / 1_000_000) * cfg.get("out_price_per_1m", 0.0)
    return round(in_cost + out_cost, 6)


def format_friendly_error(exc):
    """Convert raw SDK errors into clear messages for rate limits, bad keys, or schema errors."""
    msg = str(exc)
    low = msg.lower()
    if "429" in low or "rate limit" in low or "resource_exhausted" in low or "quota" in low:
        return f"Rate limit hit (429). Please wait 15–30 seconds or switch provider in the sidebar. Details: {msg[:180]}"
    if "401" in low or "403" in low or "api key" in low or "unauthorized" in low or "invalid_api_key" in low:
        return f"Invalid or missing API key. Check your .env file (never share keys). Details: {msg[:180]}"
    return msg


def log_call(
    provider,
    model,
    task="chat",
    input_tokens=0,
    output_tokens=0,
    latency_sec=0.0,
    success=True,
    retries=0,
    error="",
    log_path=DEFAULT_LOG_PATH,
):
    """Append one API call record to results/calls_log.csv."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    file_exists = os.path.isfile(log_path) and os.path.getsize(log_path) > 0
    total_tokens = int(input_tokens) + int(output_tokens)
    est_cost = estimate_cost_usd(provider, input_tokens, output_tokens)

    fieldnames = [
        "timestamp",
        "provider",
        "model",
        "task",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "latency_sec",
        "est_cost_usd",
        "success",
        "retries",
        "error",
    ]

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "provider": provider.lower(),
        "model": model,
        "task": task,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": total_tokens,
        "latency_sec": round(float(latency_sec), 3),
        "est_cost_usd": est_cost,
        "success": bool(success),
        "retries": int(retries),
        "error": str(error)[:200],
    }

    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return row


def chat(
    provider,
    messages,
    stream=False,
    model=None,
    temperature=0.3,
    max_tokens=512,
    response_format=None,
    task="chat",
    log_to_csv=True,
    **extra_params,
):
    """
    Unified chat function for Gemini, Groq, and optional OpenAI.
    - If stream=False: returns a dict with text, tokens, latency_sec, est_cost_usd, error.
    - If stream=True : returns a generator yielding text chunks (for st.write_stream / terminal).
    """
    p = provider.lower()
    chosen_model = model or get_provider_model(p, vision=False)

    request_kwargs = {
        "model": chosen_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if response_format is not None:
        request_kwargs["response_format"] = response_format
    request_kwargs.update(extra_params)

    if stream:
        def _stream_generator():
            start_t = time.time()
            first_token_t = None
            chunks = []
            try:
                client = get_openai_compatible_client(p)
                stream_resp = client.chat.completions.create(**request_kwargs)
                for chunk in stream_resp:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        if first_token_t is None:
                            first_token_t = time.time() - start_t
                        chunks.append(delta)
                        yield delta
                total_t = time.time() - start_t
                if log_to_csv:
                    approx_out = max(1, len("".join(chunks)) // 4)
                    log_call(p, chosen_model, task=f"{task}_stream", output_tokens=approx_out, latency_sec=total_t, success=True)
            except Exception as exc:
                total_t = time.time() - start_t
                err_msg = format_friendly_error(exc)
                if log_to_csv:
                    log_call(p, chosen_model, task=f"{task}_stream", latency_sec=total_t, success=False, error=err_msg)
                yield f"\n[Error: {err_msg}]"

        return _stream_generator()

    # Non-streaming call
    start_t = time.time()
    try:
        client = get_openai_compatible_client(p)
        resp = client.chat.completions.create(**request_kwargs)
        latency = round(time.time() - start_t, 3)

        text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", 0) or 0
        out_tok = getattr(usage, "completion_tokens", 0) or 0
        tot_tok = getattr(usage, "total_tokens", in_tok + out_tok) or 0
        est_cost = estimate_cost_usd(p, in_tok, out_tok)

        if log_to_csv:
            log_call(p, chosen_model, task=task, input_tokens=in_tok, output_tokens=out_tok, latency_sec=latency, success=True)

        return {
            "text": text,
            "provider": p,
            "model": chosen_model,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "latency_sec": latency,
            "est_cost_usd": est_cost,
            "error": None,
        }
    except Exception as exc:
        latency = round(time.time() - start_t, 3)
        err_msg = format_friendly_error(exc)
        if log_to_csv:
            log_call(p, chosen_model, task=task, latency_sec=latency, success=False, error=err_msg)
        return {
            "text": "",
            "provider": p,
            "model": chosen_model,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "latency_sec": latency,
            "est_cost_usd": 0.0,
            "error": err_msg,
        }


def strip_code_fences(raw_text):
    """Remove ```json ... ``` or ``` ... ``` markdown wrappers cleanly."""
    if not raw_text:
        return ""
    text = str(raw_text).strip()
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def safe_parse_json(raw_text):
    """Strip code fences and parse JSON with json.loads."""
    cleaned = strip_code_fences(raw_text)
    return json.loads(cleaned)


def get_structured(
    provider,
    schema_model,
    messages,
    max_retries=3,
    model=None,
    temperature=0.1,
    max_tokens=1024,
    task="structured",
    mock_responses=None,
    log_to_csv=True,
):
    """
    Task 5: Call the provider, parse JSON, and validate against a Pydantic BaseModel.
    If JSON parsing or Pydantic validation fails, append the exact error back into
    messages and retry up to max_retries times.

    mock_responses (optional list[str]): used in unit tests / Task 5 proof to simulate
    a bad first output followed by a corrected output without spending API calls.
    """
    p = provider.lower()
    chosen_model = model or get_provider_model(p, vision=False)
    schema_json = json.dumps(schema_model.model_json_schema(), indent=2)

    # Always include the word JSON + exact schema (required by Groq json_object mode too!)
    schema_instruction = (
        "You MUST return ONLY a valid JSON object matching this exact JSON Schema "
        "(no markdown code fences, no extra prose):\n"
        f"{schema_json}"
    )

    working_messages = [{"role": "system", "content": schema_instruction}] + list(messages)
    total_in = 0
    total_out = 0
    total_latency = 0.0
    last_error = ""
    last_raw = ""

    for attempt in range(1, max_retries + 1):
        if mock_responses is not None:
            idx = min(attempt - 1, len(mock_responses) - 1)
            raw_text = mock_responses[idx]
            call_err = None
        else:
            resp_fmt = {"type": "json_object"}
            res = chat(
                provider=p,
                messages=working_messages,
                stream=False,
                model=chosen_model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=resp_fmt,
                task=task,
                log_to_csv=False,
            )
            total_in += res["input_tokens"]
            total_out += res["output_tokens"]
            total_latency += res["latency_sec"]
            raw_text = res["text"]
            call_err = res["error"]

        last_raw = raw_text

        if call_err:
            last_error = call_err
            if "429" in call_err or "Rate limit" in call_err:
                time.sleep(2 * attempt)
            continue

        try:
            parsed = safe_parse_json(raw_text)
            validated = schema_model.model_validate(parsed)
            if log_to_csv and mock_responses is None:
                log_call(
                    p,
                    chosen_model,
                    task=task,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    latency_sec=total_latency,
                    success=True,
                    retries=attempt - 1,
                )
            return {
                "data": validated,
                "raw_text": raw_text,
                "attempts": attempt,
                "retries": attempt - 1,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "latency_sec": round(total_latency, 3),
                "est_cost_usd": estimate_cost_usd(p, total_in, total_out),
                "error": None,
            }
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = str(exc)
            # Send the validation error back to the model so it fixes the mistake!
            working_messages.append({"role": "assistant", "content": raw_text or "(empty)"})
            working_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed validation with this error:\n{last_error}\n\n"
                        "Fix the JSON and return ONLY a valid JSON object matching the schema."
                    ),
                }
            )

    if log_to_csv and mock_responses is None:
        log_call(
            p,
            chosen_model,
            task=task,
            input_tokens=total_in,
            output_tokens=total_out,
            latency_sec=total_latency,
            success=False,
            retries=max_retries - 1,
            error=last_error,
        )

    return {
        "data": None,
        "raw_text": last_raw,
        "attempts": max_retries,
        "retries": max_retries - 1,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "total_tokens": total_in + total_out,
        "latency_sec": round(total_latency, 3),
        "est_cost_usd": estimate_cost_usd(p, total_in, total_out),
        "error": f"Validation failed after {max_retries} attempts: {last_error}",
    }


def encode_image_to_data_url(image_input):
    """
    Convert a local file path or raw image bytes into a base64 data URL
    suitable for OpenAI-compatible Vision endpoints (Gemini, Groq, OpenAI).
    """
    if isinstance(image_input, (bytes, bytearray)):
        raw_bytes = bytes(image_input)
        mime = "image/png"
    else:
        path = str(image_input)
        ext = os.path.splitext(path)[1].lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        with open(path, "rb") as f:
            raw_bytes = f.read()
    b64 = base64.b64encode(raw_bytes).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def analyze_images(
    provider,
    image_inputs,
    prompt,
    schema_model=None,
    max_retries=3,
    model=None,
    temperature=0.1,
    task="vision",
):
    """
    Task 9: Send 1 to 5 images + a text prompt to Gemini, Groq, or OpenAI vision models.
    If schema_model is provided, validates the response using get_structured().
    """
    p = provider.lower()
    if p == "groq" and len(image_inputs) > 5:
        return {"data": None, "text": "", "error": "Groq Vision supports at most 5 images per request."}

    chosen_model = model or get_provider_model(p, vision=True)
    content_parts = [{"type": "text", "text": prompt}]
    for img in image_inputs:
        content_parts.append({"type": "image_url", "image_url": {"url": encode_image_to_data_url(img)}})

    messages = [{"role": "user", "content": content_parts}]

    if schema_model is not None:
        return get_structured(
            provider=p,
            schema_model=schema_model,
            messages=messages,
            max_retries=max_retries,
            model=chosen_model,
            temperature=temperature,
            max_tokens=1500,
            task=task,
        )

    return chat(
        provider=p,
        messages=messages,
        stream=False,
        model=chosen_model,
        temperature=temperature,
        max_tokens=1024,
        task=task,
    )


def create_placeholder_image(out_path, title="Image Generation Fallback", reason="API unavailable"):
    """Create a clean placeholder PNG so the Story Chain never crashes on an image API error."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img = Image.new("RGB", (768, 512), color=(235, 240, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 748, 492], outline=(37, 99, 235), width=4)
    draw.text((45, 180), title[:60], fill=(15, 23, 42))
    draw.text((45, 230), f"Placeholder created because: {str(reason)[:75]}", fill=(100, 116, 139))
    img.save(out_path, format="PNG")
    return out_path


def generate_image_cloudflare(prompt, out_path, num_steps=4, max_retries=2):
    """
    Task 8: Generate an image using Cloudflare Workers AI (@cf/black-forest-labs/flux-1-schnell).
    Retries with simple backoff; falls back to a clean placeholder PNG + logs the error on failure.
    """
    load_dotenv()
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    model_id = os.getenv("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip()

    if not account_id or not api_token or account_id.startswith("your_") or api_token.startswith("your_"):
        err = "Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN in .env"
        create_placeholder_image(out_path, title="Cloudflare Key Missing", reason=err)
        log_call("cloudflare", model_id, task="image_gen", success=False, error=err)
        return {"path": out_path, "used_placeholder": True, "latency_sec": 0.0, "error": err}

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_id}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload = {"prompt": str(prompt), "num_steps": int(num_steps)}

    last_err = ""
    start_t = time.time()

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if resp.status_code == 200:
                ctype = resp.headers.get("Content-Type", "")
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                if "application/json" in ctype:
                    body = resp.json()
                    b64_img = body.get("result", {}).get("image")
                    if not b64_img:
                        raise ValueError(f"Unexpected Cloudflare JSON response: {str(body)[:150]}")
                    img_bytes = base64.b64decode(b64_img)
                    Image.open(io.BytesIO(img_bytes)).save(out_path, format="PNG")
                else:
                    Image.open(io.BytesIO(resp.content)).save(out_path, format="PNG")

                latency = round(time.time() - start_t, 3)
                log_call("cloudflare", model_id, task="image_gen", latency_sec=latency, success=True, retries=attempt - 1)
                return {"path": out_path, "used_placeholder": False, "latency_sec": latency, "error": None}
            else:
                last_err = f"HTTP {resp.status_code}: {resp.text[:180]}"
        except Exception as exc:
            last_err = str(exc)

        time.sleep(2 * attempt)

    latency = round(time.time() - start_t, 3)
    create_placeholder_image(out_path, title="Story Scene (Fallback)", reason=last_err)
    log_call("cloudflare", model_id, task="image_gen", latency_sec=latency, success=False, retries=max_retries - 1, error=last_err)
    return {"path": out_path, "used_placeholder": True, "latency_sec": latency, "error": last_err}
