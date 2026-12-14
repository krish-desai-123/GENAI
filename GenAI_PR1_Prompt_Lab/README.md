<div align="center">

# 🧪 Prompt Lab — Generative AI (PR 1)

**A Gemini-Powered Streamlit Prompt Engineering Studio & Human-in-the-Loop Feedback System**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemini API](https://img.shields.io/badge/Gemini_API-google--genai-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Model](https://img.shields.io/badge/MODEL__ID-gemini--3.5--flash--lite-10B981?style=for-the-badge)](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite)
[![GRID](https://img.shields.io/badge/GRID-10061-6366F1?style=for-the-badge)](#)

*Built by **Krish Desai** (`GRID: 10061`) · **Red & White Skill Education** · Generative AI Foundations*

</div>

---

## 🎯 Project Overview

**Prompt Lab** is a hands-on Generative AI evaluation and feedback application built around Google's `google-genai` SDK and Streamlit. Using a balanced, held-out test set of **30 airline tweets** (`10 negative`, `10 neutral`, `10 positive`, `random_state=42`) from Kaggle's *Twitter US Airline Sentiment* dataset (`14,640` rows total), the project measures how prompting techniques, sampling parameters, modern AI tools, and human feedback loops affect LLM reliability on noisy real-world text.

### ✨ Highlights from Live Runs
- **Model Selection Validated Live:** `gemini-3.5-flash-lite` responded in **1.99s** (`88` tokens) vs. `gemini-3.8-flash` at **93.36s** (`172` tokens) on the exact same classification prompt.
- **Prompting Study:** On completed (non-throttled) API calls, **Few-Shot** achieved **100.0% (8/8)** and **Chain-of-Thought** achieved **87.5% (7/8)**; adding explicit neutral/sarcasm rules lifted **Zero-Shot** from **36.67% → 43.33%** (`+6.66%` accuracy, `+0.0932` Macro-F1).
- **Determinism & Controls Verified:** `seed=42` at `temperature=0.0` returned **3/3 identical outputs** (`"Mumbai, Delhi, and Bengaluru."`), and `stop_sequences=["5"]` cleanly halted counting at `"1, 2, 3, 4,"`.
- **100% Automated Verification:** **3/3** Copilot unit tests, **8/8** Prompt Lab robustness tests, and **5/5** SQLite queries on all `14,640` tweets passed cleanly.

---

## 🧠 Active Model & Selection Rationale

| Property | Value |
| :--- | :--- |
| **Selected `MODEL_ID`** | `gemini-3.5-flash-lite` |
| **Comparison Model** | `gemini-3.8-flash` |
| **Date Verified** | **December 14, 2026** (`2026-12-14`) |
| **First Live Call Stats** | `20` input tokens · `123` output tokens · `143` total tokens · `2.798s` latency |

### Live 2-Model Comparison (Task 3)

| Model ID | Latency (s) | Total Tokens | Live Behavior Observed |
| :--- | :---: | :---: | :--- |
| **`gemini-3.5-flash-lite`** | **1.992s** | **88** | Fast, clean `Negative` classification with a concise explanation. |
| `gemini-3.8-flash` | 93.362s | 172 | Much slower under free-tier load; internal reasoning tokens truncated the short output budget (`max_output_tokens=120`). |

**Conclusion:** `gemini-3.5-flash-lite` is the clear winner for high-volume classification and interactive Streamlit apps.

---

## 🎥 Demo Video

- **File:** `GenAI_PR1_KrishDesai_10061.mp4` *(5–10 min · Face PIP · Live app demo · Zero API keys shown)*
- **Watch Link:** `[Paste your Google Drive / Unlisted YouTube link here]`

---

## 📸 Live Streamlit Application Screenshots

### 1. Tab 1 — Prompt Playground (`Zero-Shot`, `temp=0.30`, `4.071s`, `48` tokens)
![Prompt Playground](screenshots/Screenshot%202026-12-14%20190116.png)

### 2. Tab 2 — Airline Tweet Classifier (Held-Out Tweet #1 — `NEGATIVE ✅ Correct`, `1.86s | 74 tok`)
![Tweet Classifier](screenshots/Screenshot%202026-12-14%20190140.png)

### 3. Tab 2 — Exact Prompt Expander & Human Feedback Form
![Prompt Expander and Feedback Form](screenshots/Screenshot%202026-12-14%20190153.png)

### 4. Tab 3 — Live Feedback Dashboard (`results/feedback.csv` + Bar Chart + CSV Export)
![Feedback Dashboard](screenshots/Screenshot%202026-12-14%20190227.png)

### 5. Tab 4 — About Prompt Lab & Feedback Loop Architecture
![About Tab](screenshots/Screenshot%202026-12-14%20190240.png)

---

## 📊 Prompting Study Results (30 Held-Out Tweets)

> ⚠️ **Sample-Size Caveat:** With **30 held-out tweets**, **1 single tweet = 3.33 percentage points** (`1 / 30`). Small differences of 3%–7% are within statistical noise.  
> ⚡ **Free-Tier Rate Limit Finding:** Rapid batch evaluation hit Google's free-tier **15 Requests Per Minute (RPM)** quota (`429 RESOURCE_EXHAUSTED`), marking throttled calls as `invalid`. Both overall metrics and **completed-call accuracy** are reported honestly below.

| Technique | Overall Accuracy | Macro-F1 | Invalid / Throttled (%) | Completed-Call Accuracy | Avg Tokens | Avg Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zero_shot`** | **36.67%** | 0.3505 | 40.00% (12/30) | 61.1% (11/18) | 35.6 | 0.839s |
| **`one_shot`** | 20.00% | 0.2500 | 66.67% (20/30) | 60.0% (6/10) | 28.7 | 0.607s |
| **`few_shot`** *(6 disjoint ex.)* | 26.67% | **0.3611** | 73.33% (22/30) | **100.0% (8/8)** | 69.6 | 0.632s |
| **`role_json`** | 20.00% | 0.2353 | 63.33% (19/30) | 54.5% (6/11) | 44.7 | 0.682s |
| **`chain_of_thought`** | 23.33% | 0.2745 | 73.33% (22/30) | **87.5% (7/8)** | 53.6 | 0.708s |

![Prompting Comparison Chart](results/prompting_comparison.png)

### Key Prompting Findings
- **Example Order Sensitivity (Few-Shot):** Reversing the order of the 6 few-shot examples shifted overall accuracy from **26.67%** (`0.3611` F1) to **46.67%** (`0.5079` F1), demonstrating both prompt-order sensitivity and rate-limit variance on small sets.
- **8-Error Analysis Insight:** The most common failure on `zero_shot` was misclassifying **neutral** tweets (factual questions, status-match checks, or casual travel mentions like `"@JetBlue going to San Juan!"`) as `positive` or `negative`.
- **Prompt Improvement (Before vs. After):** Adding explicit classification rules for plain questions (`neutral`) and sarcastic complaints (`negative`) improved `zero_shot` from **36.67% → 43.33%** accuracy and **0.3505 → 0.4437** Macro-F1.

---

## 🎛️ Sampling Parameter Findings (Task 5)

### Live Sweep & API Boundary Results (`results/parameter_sweep_results.csv`)

| Parameter | Value | Unique Outputs (of 5) | Avg Jaccard | Live API Behavior / Documented Error |
| :--- | :---: | :---: | :---: | :--- |
| `temperature` | `0.0` | 5 | 0.1137 | Clean run — creative prompt still varied slightly without fixed `seed`. |
| `temperature` | `0.4` | 4 | 0.1072 | `503 UNAVAILABLE` transient high-demand spike on 1 of 5 calls. |
| `temperature` | `0.8` | 5 | 0.1376 | Clean run — diverse slogans generated. |
| `temperature` | `1.2` | 2 | 0.0000 | Hit `429 RESOURCE_EXHAUSTED` (Free Tier 15 RPM quota limit). |
| `top_p` / `top_k` | `0.2–0.95` / `1–40` | 0–1 | 1.0000 | Blocked by `429 RESOURCE_EXHAUSTED` (15 RPM limit on `gemini-3.5-flash-lite`). |

### Determinism, Consistency & Stop Sequence Tests
- **Classification Consistency (3 repeats):** `Temp=0.0` → `['negative', 'negative', 'negative']` (**Consistent: True**); `Temp=1.0` → `['negative', 'negative', 'negative']` (**Consistent: True**).
- **Seed / Determinism (`seed=42`, `temp=0.0`):** Returned `['Mumbai, Delhi, and Bengaluru.', 'Mumbai, Delhi, and Bengaluru.', 'Mumbai, Delhi, and Bengaluru.']` (**All identical: True**).
- **Stop Sequence (`stop_sequences=["5"]`):** Halted cleanly at `1, 2, 3, 4,`.

### Recommended Settings by Use Case

| Use Case | Temperature | Top-P | Max Tokens | Why It Works |
| :--- | :---: | :---: | :---: | :--- |
| **Sentiment Classification / JSON** | `0.0` | `0.95` | `64–128` | Strict formatting and repeatability. |
| **Customer Support FAQ Replies** | `0.2–0.3` | `0.90` | `256` | Polite tone without inventing policies. |
| **Python / SQL Code Generation** | `0.1–0.2` | `0.90` | `512` | High syntax precision. |
| **Marketing Slogans** | `0.8–1.0` | `0.95` | `150` | Fresh phrasing across runs. |
| **Creative Storytelling** | `1.0–1.2` | `0.95` | `800` | Richer vocabulary and narrative variety. |

---

## 🧰 AI Tools, Custom Blueprint, Gemini Skill & Mini-Labs (Task 6)

| Tool (Free Tier) | Best Use Case | Verified Outcome |
| :--- | :--- | :--- |
| **Google AI Studio & Gemini API** | Prototyping, sweeps, multimodal | Primary engine (`gemini-3.5-flash-lite` + `gemini-3.8-flash`). |
| **ChatGPT (Free)** | General writing & coding | Custom GPT creation retired on personal accounts (Dec 2026) → Blueprint built instead. |
| **Claude (Free)** | Structured reasoning & JSON | Strong instruction adherence; tighter peak-hour cap. |
| **Meta AI / Grok (Free)** | Fast general Q&A | Quick replies; occasionally wraps JSON in extra text. |
| **Gemini Skills (ex-Gems)** | Reusable custom workflows | Designed `airline-tweet-auditor` skill + 5 edge-case tests (Gems → Skills, Nov 2026). |
| **NotebookLM** | Source-grounded Q&A | Grounded citation workflow for project docs. |
| **GitHub Copilot (Free)** | IDE code & unit tests | ✅ **3/3 unit tests passed** (`tests/test_copilot_mini_lab.py`). |
| **Quadratic AI (Free Personal)** | Spreadsheet + Python grid | Cross-checked airline counts against held-out dataset. |
| **Text2SQL.ai (Free Trial)** | Natural language → SQL | ✅ **5/5 SQL queries verified** on SQLite (`14,640` rows). |

- **Custom GPT Blueprint Outcome (`Airline Triage Assistant`):** Tested live as a Gemini System Instruction in `GenAI_PR1.ipynb`. It accurately classified the stranded US Airways passenger tweet as `Sentiment: negative`, `Urgency: High` and the Southwest praise tweet as `Sentiment: positive`, `Urgency: Low`, drafting calm 2-sentence replies without promising unauthorized refunds.
- **Text2SQL.ai SQLite Findings (`14,640` tweets):** `9,178` negative · `3,099` neutral · `2,363` positive; **United** had the most negative tweets (`2,633`); **Customer Service Issue** was the #1 complaint (`2,910`); **Virgin America** led positive sentiment (`30.16%`).

---

## 🧩 Concept Diagrams (Task 2)

| AI → ML → DL → GenAI Hierarchy | Course Stack & Prompt Lab Mapping |
| :---: | :---: |
| ![Nested AI Diagram](results/ai_nested_diagram.png) | ![Course Layers Mapping](results/course_layers_and_feedback_map.png) |

---

## 🚀 Quick Setup & Verification

> 🔐 **Key Safety:** `.env` is ignored in `.gitignore` before the first commit and loaded strictly via `python-dotenv`—never printed, logged, or uploaded.

```bash
# 1. Create & activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1        # Windows PowerShell (Mac/Linux: source venv/bin/activate)

# 2. Install packages
pip install -r requirements.txt

# 3. Create local .env with your free key from https://aistudio.google.com/apikey
echo GEMINI_API_KEY=your_key_here > .env

# 4. Launch the apps
streamlit run hello_streamlit.py   # Task 1 warmup app
streamlit run app.py               # Task 7 4-tab Prompt Lab

# 5. Run all automated tests & SQLite verification
python -m unittest tests/test_copilot_mini_lab.py -v
python -m unittest tests/test_robustness.py -v
python tests/run_sql_mini_lab.py
```

---

## 📁 Repository Structure

```text
GenAI_PR1_Prompt_Lab/
├── app.py                              # Task 7: 4-tab Streamlit Prompt Lab + Feedback Dashboard
├── hello_streamlit.py                  # Task 1: Hello Streamlit + Gemini warmup app
├── llm_utils.py                        # Gemini API helper, 5 prompt builders & CSV feedback logger
├── GenAI_PR1.ipynb                     # Tasks 1–6: Executed Jupyter Notebook
├── GenAI_PR1.html                      # Clean HTML export of the executed notebook
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Protects .env, venv/, __pycache__/, checkpoints
├── data/
│   ├── Tweets.csv                      # Kaggle US Airline Sentiment dataset (14,640 rows)
│   ├── held_out_30_tweets.csv          # Exact 30 held-out tweets (10/class, random_state=42)
│   └── few_shot_examples.csv           # 6 few-shot examples strictly outside the held-out set
├── results/
│   ├── prompting_results.csv           # Live Task 4 metrics across all 5 techniques
│   ├── prompting_predictions.csv       # Full 150-row prediction log
│   ├── prompting_comparison.png        # Task 4 accuracy bar chart
│   ├── parameter_sweep_results.csv     # Live Task 5 sweep & API error log
│   ├── feedback.csv                    # Live Streamlit feedback log
│   ├── sql_mini_lab_verification.csv   # Task 6 SQLite 5-query verification log
│   ├── ai_nested_diagram.png           # Task 2 nested AI diagram
│   └── course_layers_and_feedback_map.png # Task 2 stack & component mapping
├── screenshots/
│   ├── Screenshot 2026-12-14 190116.png  # Tab 1: Prompt Playground
│   ├── Screenshot 2026-12-14 190140.png  # Tab 2: Airline Tweet Classifier
│   ├── Screenshot 2026-12-14 190153.png  # Tab 2: Prompt Expander & Feedback Form
│   ├── Screenshot 2026-12-14 190227.png  # Tab 3: Feedback Dashboard
│   └── Screenshot 2026-12-14 190240.png  # Tab 4: About Prompt Lab
└── tests/
    ├── test_copilot_mini_lab.py        # 3 verified unit tests (Task 6)
    ├── test_robustness.py              # 8 verified robustness tests (Task 7)
    └── run_sql_mini_lab.py             # 5 verified SQLite queries (Task 6)
```

---

## 🤖 AI-Use Declaration

In accordance with **Red & White Skill Education's PR 1 guidelines**:
- **AI Assistance Used:** I used Google Gemini to help structure the repository, draft clean Python boilerplate for `llm_utils.py`, `app.py`, and test scripts, check current December 2026 Gemini API model IDs, and polish this `README.md` from my executed results.


---

<div align="center">
Made with 💙 by <b>Krish Desai</b> (GRID: 10061) · <a href="https://github.com/krish-desai-123">@krish-desai-123</a>
</div>
