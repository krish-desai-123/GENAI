# %% [markdown]
# # Automated Content Engine for YouTube (Gemini version)
# Audio or transcript -> content pack -> Hindi translation -> files.

# %% Imports and settings
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL") or "gemini-3.5-flash-lite"
AUDIO_TYPES = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
_client = None


# %% Gemini helpers
def get_client():
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key or key == "paste_your_key_here":
            raise RuntimeError("Add your GEMINI_API_KEY to the .env file (see README.md).")
        _client = genai.Client(api_key=key)
    return _client


def ask_gemini(contents, schema=None):
    """Call Gemini. Retries when busy, then tries the fallback model."""
    config = None
    if schema:
        config = types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=schema)
    last_error = None
    for model in (MODEL, FALLBACK_MODEL):
        for attempt in range(3):
            try:
                response = get_client().models.generate_content(
                    model=model, contents=contents, config=config)
                if not response.text:
                    raise RuntimeError("Gemini returned an empty response.")
                return response.text
            except errors.APIError as e:
                last_error = e
                if e.code == 404:
                    break  # model not available, try the fallback
                if e.code not in (429, 500, 503):
                    raise
                if attempt < 2:
                    wait = 15 * (attempt + 1)
                    print(f"  {model} is busy or rate limited ({e.code}). Waiting {wait}s...")
                    time.sleep(wait)
    raise last_error


# %% Step 1: Transcribe audio (replaces Whisper)
def transcribe_audio(audio_path):
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.suffix.lower() not in AUDIO_TYPES:
        raise ValueError(f"Unsupported audio type. Use one of: {', '.join(sorted(AUDIO_TYPES))}")
    uploaded = get_client().files.upload(file=str(path))
    try:
        while uploaded.state and uploaded.state.name == "PROCESSING":
            time.sleep(2)
            uploaded = get_client().files.get(name=uploaded.name)
        if uploaded.state and uploaded.state.name == "FAILED":
            raise RuntimeError("Gemini could not process this audio file.")
        return ask_gemini([
            "Transcribe this audio as plain text in the language spoken. "
            "No timestamps, speaker labels or comments.", uploaded]).strip()
    finally:
        get_client().files.delete(name=uploaded.name)


# %% Step 2: The mega prompt (one call for the whole pack)
class SocialPosts(BaseModel):
    twitter: str
    linkedin: str
    instagram: str


class ContentPack(BaseModel):
    title_slug: str
    blog_post: str
    seo_title: str
    seo_description: str
    key_takeaways: list[str]
    social_posts: SocialPosts
    thumbnail_prompt: str


MEGA_PROMPT = """You are the content team for a YouTube creator.
Given the transcript of a new video, produce a complete content pack in English.
Use only facts found in the transcript.

- title_slug: short lowercase words joined by hyphens.
- blog_post: warm, friendly, written for a viewer, about 600 words, Markdown with H2 section headings.
- seo_title: 50-60 characters, includes the main topic phrase, no clickbait.
- seo_description: 140-160 characters, one plain sentence of value plus a soft call to action.
- key_takeaways: exactly 5 bullets, each under 15 words.
- social_posts.twitter: 1-2 short lines and 2 hashtags, under 250 characters.
- social_posts.linkedin: 3-5 short professional lines ending with a question.
- social_posts.instagram: a friendly caption with a call to action and 5 hashtags.
- thumbnail_prompt: one sentence describing a bold visual concept.

TRANSCRIPT:
{transcript}
"""


def generate_content_pack(transcript):
    text = ask_gemini(MEGA_PROMPT.format(transcript=transcript), ContentPack)
    return ContentPack.model_validate_json(text).model_dump()


# %% Step 3: Hindi translation
class HindiPack(BaseModel):
    blog_post_hi: str
    key_takeaways_hi: list[str]


TRANSLATION_PROMPT = """Translate the following English content into natural, conversational Hindi
in Devanagari script. Keep the Markdown structure exactly. Keep product names and code as they are.

ENGLISH CONTENT (JSON):
{content}
"""


def translate_to_hindi(pack):
    content = {"blog_post": pack["blog_post"], "key_takeaways": pack["key_takeaways"]}
    text = ask_gemini(
        TRANSLATION_PROMPT.format(content=json.dumps(content, ensure_ascii=False)), HindiPack)
    return HindiPack.model_validate_json(text).model_dump()


# %% Step 4: Save the pack, one folder per video
def bullets(items):
    return "\n".join(f"- {item}" for item in items) + "\n"


def to_json(data):
    return json.dumps(data, ensure_ascii=False, indent=2)


def save_pack(pack, hindi, transcript, out_root="content_output"):
    slug = re.sub(r"[^a-z0-9]+", "-", pack["title_slug"].lower()).strip("-")[:60] or "video"
    folder = Path(out_root) / slug
    if folder.exists():  # never overwrite an earlier pack
        folder = Path(out_root) / f"{slug}-{datetime.now():%Y%m%d-%H%M%S}"
    folder.mkdir(parents=True)
    files = {
        "blog_post_en.md": pack["blog_post"],
        "blog_post_hi.md": hindi["blog_post_hi"],
        "takeaways_en.md": bullets(pack["key_takeaways"]),
        "takeaways_hi.md": bullets(hindi["key_takeaways_hi"]),
        "seo.json": to_json({"title": pack["seo_title"], "description": pack["seo_description"]}),
        "social.json": to_json(pack["social_posts"]),
        "thumbnail_prompt.txt": pack["thumbnail_prompt"],
        "pack.json": to_json({**pack, **hindi}),
        "transcript.txt": transcript,
    }
    for name, content in files.items():
        (folder / name).write_text(content, encoding="utf-8")
    return folder


# %% Step 5: Full pipeline
def run_pipeline(audio_path=None, transcript=None, out_root="content_output"):
    if not transcript:
        if not audio_path:
            raise ValueError("Provide either audio_path or transcript.")
        print("Transcribing audio...")
        transcript = transcribe_audio(audio_path)
    print(f"Transcript: {len(transcript)} characters")
    print("Generating content pack...")
    pack = generate_content_pack(transcript)
    print(f"Slug: {pack['title_slug']}")
    print("Translating to Hindi...")
    hindi = translate_to_hindi(pack)
    folder = save_pack(pack, hindi, transcript, out_root)
    print(f"Saved to: {folder}")
    return folder


# %% Demo
DEMO_TRANSCRIPT = """In today's video we look at how to use the Gemini API from Python in five minutes.
First you install the google-genai package with pip. Then you create a free API key in Google AI Studio
and keep it in a .env file, never inside your code. Next you create a client, choose a Flash model and
call generate_content with your prompt. Finally you print the response text. The free tier has rate
limits, so if you see a 429 error, wait a little and try again."""


def main():
    parser = argparse.ArgumentParser(description="YouTube content engine (Gemini)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--audio", help="path to an audio file")
    source.add_argument("--transcript", help="path to a .txt transcript")
    source.add_argument("--demo", action="store_true", help="use the built-in demo transcript")
    args = parser.parse_args()
    if not (args.audio or args.transcript or args.demo):
        parser.print_help()
        return
    try:
        text = DEMO_TRANSCRIPT if args.demo else None
        if args.transcript:
            text = Path(args.transcript).read_text(encoding="utf-8-sig").strip()
        run_pipeline(audio_path=args.audio, transcript=text)
    except (RuntimeError, ValueError, OSError, errors.APIError) as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
