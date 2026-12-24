<div align="center">

# 🧰 Multi-Provider AI Toolkit — Generative AI (PR 2)

**One Unified Streamlit App Switching Between Gemini, Groq & Optional OpenAI — with Validated Pydantic Outputs, Cloudflare FLUX.1 Story Chaining & Vision Invoice Extraction**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-5_Tools-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2_Validated-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Free Path](https://img.shields.io/badge/Cost-100%25_Free_Path-10B981?style=for-the-badge)](#)
[![GRID](https://img.shields.io/badge/GRID-10061-6366F1?style=for-the-badge)](#)

*Built by **Krish Desai** (`GRID: 10061`) · **Red & White Skill Education** · Chapter 2: APIs, Structured Outputs & Multimodal AI*

</div>

---

## 🎯 Project Overview

This project builds a modular, **100% free-tier** Multi-Provider AI Toolkit featuring a sidebar provider switcher (**Google Gemini** / **Groq** / optional **OpenAI**) and **5 validated AI tools**:
1. **💬 WhatsApp Reply Assistant** — Incoming sentiment + 3 tailored reply options across English, Hindi, Gujarati, and Hinglish.
2. **🧱 JSON Dataset Generator** — Generates schema-checked synthetic JSON arrays with one-click download.
3. **📝 Notes Quiz Maker** — Turns 200–800 words of study notes into grounded MCQs with interactive grading.
4. **🎨 Story Image Creator** — Chained pipeline (`Idea + Style → Story JSON → Consistent Character Prompts → Cloudflare FLUX.1 schnell PNGs → Storybook`) with retries, JSON checkpointing, and placeholder fallback.
5. **🧾 Vision & Invoice Extractor** — Image Describer (3 levels + alt text), Document Analyzer, 2-Image Comparison, and a **Pydantic Invoice Extractor** that enforces `sum(lines) == subtotal` and `subtotal + tax == total` (±0.01), flagging math failures for human review.

---

## 🧠 Active Free-Path Models *(Verified: 2026-12-23)*

| Provider | Role | Model ID | Endpoint / SDK |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | Text, JSON, Vision | `gemini-3.5-flash-lite` | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| **Groq** | Ultra-fast Text & JSON | `llama-3.3-70b-versatile` | `https://api.groq.com/openai/v1` |
| **Groq Vision** | Multimodal Vision & JSON | `qwen/qwen3.8-27b` | `https://api.groq.com/openai/v1` (up to 5 images/req) |
| **Cloudflare Workers AI** | Free Image Generation | `@cf/black-forest-labs/flux-1-schnell` | `POST /client/v4/accounts/{id}/ai/run/...` |
| **OpenAI *(Optional)*** | Prepaid Comparison | `gpt-5-mini` | Standard OpenAI SDK (optional, not required) |

---

## 🎥 Demo Video

- **Filename:** `GenAI_PR2_KrishDesai_10061.mp4` *(5–10 min · Face PIP · Live demos · Zero keys visible)*
- **Watch Link:** `[Paste your Google Drive / Unlisted YouTube link here]`

---

## 🚀 Setup on the 100% Free Path

> 🔐 **Security Rule:** `.env` is listed in `.gitignore` **before the first commit**. Never commit or print API keys, and never send real personal chats or real invoices to free-tier endpoints.

```bash
# 1. Create & activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1        # Windows PowerShell (Mac/Linux: source venv/bin/activate)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy .env.example to .env and paste your FREE keys:
#    - Gemini:     https://aistudio.google.com/apikey
#    - Groq:       https://console.groq.com/keys
#    - Cloudflare: https://dash.cloudflare.com -> Workers AI -> Use REST API
copy .env.example .env

# 4. Run automated verification tests
python -m unittest tests/test_pr2_core.py -v

# 5. Run the Task 2 terminal chatbot & Task 10 Streamlit app
python terminal_chatbot.py
streamlit run app.py
```

---

## 📊 Experiment Results *(Populate from `GenAI_PR2.ipynb` live run)*

Run **Kernel → Restart & Run All** on `GenAI_PR2.ipynb` to generate live tables in `results/`:
- `results/token_study.csv` — `tiktoken` chars/token across English, Hindi, Gujarati, Python code & Emoji
- `results/tokens_vs_turns.png` — Sliding-window multi-turn token usage plot
- `results/json_reliability.csv` — 20-run parse-success % & schema-valid % across Prompt-Only vs JSON Mode
- `results/retry_stats.csv` — Pydantic retry loop distribution (Attempt 1 / 2 / 3 / Fail)
- `results/translation_study.csv` — English → Hindi → Gujarati → Back-translation + native speaker ratings
- `results/invoice_accuracy_results.csv` — Per-field accuracy across all 6 invoices (`invoice_06_bad_math.png` flagged for human review!)
- `results/calls_log.csv` — Live multi-provider speed, cost & reliability log

---

## 💭 Short Reflection (Limits, Hallucination, Privacy & Agent Boundary)

- **Limits & Hallucination:** Even with JSON mode enabled, LLMs can misread tiny invoice digits or invent plausible-sounding quiz facts; Pydantic math checks and groundedness verification catch these before downstream use.
- **Privacy:** Free-tier API providers may log prompts to improve models, so only synthetic chats, personal study notes, and fake/template invoices are used here.
- **What Would Need an Agent:** Automatically emailing vendors to dispute `invoice_06_bad_math.png`, checking live ERP inventory, or autonomously scheduling follow-up payments would require an **Agentic AI** workflow (tool calling + approval loops).

---

## 🤖 AI-Use Declaration

In accordance with **Red & White Skill Education's PR 2 guidelines**:
- **AI Assistance Used:** I used Google Gemini to help design the clean modular architecture (`llm_client.py`, `schemas.py`, `app.py`), write unit tests and synthetic test invoices/images, and verify December 2026 provider endpoints and model IDs.
- **My Own Execution & Verification:** I set up my local virtual environment and free API keys in `.env`, ran `GenAI_PR2.ipynb` and `app.py` locally, verified the live multi-provider outputs, native translation ratings, and invoice accuracy results, captured all screenshots, and recorded the live demo walkthrough in my own words.

---

<div align="center">
Made with 💙 by <b>Krish Desai</b> (GRID: 10061) · <a href="https://github.com/krish-desai-123">@krish-desai-123</a>
</div>
