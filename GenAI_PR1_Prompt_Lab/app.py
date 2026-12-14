"""
app.py
Task 7 Deliverable: Prompt Lab — Gemini-powered Streamlit App with Feedback Loop.

Tabs:
1. Playground       -> Test techniques, tune sliders, inspect latency & tokens
2. Tweet Classifier -> Classify held-out or custom tweets, inspect full prompt, rate output
3. Feedback Dashboard -> View ratings from results/feedback.csv, positive rate by technique, download CSV
4. About            -> Project overview, model info, and feedback-loop workflow

Run with: streamlit run app.py
Author: Krish Desai (GRID: 10061)
"""

import os
import pandas as pd
import streamlit as st

from llm_utils import (
    MODEL_CHECKED_DATE,
    build_tweet_prompt,
    call_gemini,
    get_model_id,
    parse_sentiment_label,
    save_feedback_row,
)

# File paths
DATA_PATH = os.path.join("data", "held_out_30_tweets.csv")
FEW_SHOT_PATH = os.path.join("data", "few_shot_examples.csv")
FEEDBACK_PATH = os.path.join("results", "feedback.csv")

TECHNIQUES = {
    "Zero-Shot": "zero_shot",
    "One-Shot": "one_shot",
    "Few-Shot (6 Examples)": "few_shot",
    "Role + JSON Output": "role_json",
    "Chain-of-Thought (CoT)": "chain_of_thought",
}

st.set_page_config(
    page_title="Prompt Lab | GenAI PR 1",
    page_icon="🧪",
    layout="wide",
)


@st.cache_data
def load_held_out_tweets():
    """Load the 30 held-out airline tweets."""
    if os.path.isfile(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame(columns=["tweet_id", "airline", "airline_sentiment", "text"])


@st.cache_data
def load_few_shot_examples():
    """Load 6 few-shot examples sampled strictly outside the held-out set."""
    if os.path.isfile(FEW_SHOT_PATH):
        df = pd.read_csv(FEW_SHOT_PATH)
        return list(zip(df["text"].tolist(), df["airline_sentiment"].tolist()))
    return None


def load_feedback_df():
    """Load saved ratings from results/feedback.csv."""
    if os.path.isfile(FEEDBACK_PATH) and os.path.getsize(FEEDBACK_PATH) > 0:
        return pd.read_csv(FEEDBACK_PATH)
    return pd.DataFrame(
        columns=[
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
    )


# Header
st.title("🧪 Prompt Lab — Gemini Prompting & Feedback Studio")
st.caption(
    f"Built by Krish Desai (GRID: 10061) | Active Model: `{get_model_id()}` (checked {MODEL_CHECKED_DATE})"
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["🎮 Playground", "✈️ Tweet Classifier", "📊 Feedback Dashboard", "ℹ️ About"]
)

# ==============================================================================
# TAB 1: PLAYGROUND
# ==============================================================================
with tab1:
    st.subheader("Prompt Playground")
    st.write("Test any prompt with different prompting styles and sampling parameters.")

    col_left, col_right = st.columns([2, 1])

    with col_right:
        st.markdown("**Sampling Parameters**")
        pg_technique_label = st.selectbox(
            "Prompting Technique", list(TECHNIQUES.keys()), key="pg_tech"
        )
        pg_temp = st.slider("Temperature", 0.0, 2.0, 0.3, 0.1, key="pg_temp")
        pg_top_p = st.slider("Top-P", 0.1, 1.0, 0.95, 0.05, key="pg_top_p")
        use_top_k = st.checkbox("Set Top-K", value=False, key="pg_use_topk")
        pg_top_k = st.slider("Top-K", 1, 64, 40, 1, key="pg_topk") if use_top_k else None
        pg_max_tokens = st.slider(
            "Max Output Tokens", 32, 1024, 256, 32, key="pg_max_tokens"
        )

    with col_left:
        pg_input = st.text_area(
            "Enter your text or prompt:",
            value="@united waited 3 hours at the gate and now they cancelled the flight without hotel vouchers.",
            height=150,
            key="pg_input",
        )
        wrap_as_classifier = st.checkbox(
            "Wrap input using selected tweet classification technique",
            value=True,
            key="pg_wrap",
        )

        if st.button("Run Prompt", type="primary", key="pg_run"):
            if not pg_input.strip():
                st.warning("Please enter some text before running.")
            else:
                tech_code = TECHNIQUES[pg_technique_label]
                if wrap_as_classifier:
                    final_prompt = build_tweet_prompt(
                        pg_input,
                        technique=tech_code,
                        few_shot_examples=load_few_shot_examples(),
                    )
                else:
                    final_prompt = pg_input.strip()

                with st.spinner("Generating response..."):
                    res = call_gemini(
                        prompt=final_prompt,
                        temperature=pg_temp,
                        top_p=pg_top_p,
                        top_k=pg_top_k,
                        max_output_tokens=pg_max_tokens,
                    )

                if res["error"]:
                    st.error(f"API Error: {res['error']}")
                else:
                    st.success("Response received!")
                    st.markdown("**Model Output:**")
                    st.code(res["text"], language="text")

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Latency (s)", f"{res['latency_sec']}s")
                    m2.metric("Input Tokens", res["input_tokens"])
                    m3.metric("Output Tokens", res["output_tokens"])
                    m4.metric("Total Tokens", res["total_tokens"])

                    with st.expander("View exact prompt sent to Gemini"):
                        st.text(final_prompt)

# ==============================================================================
# TAB 2: TWEET CLASSIFIER + FEEDBACK LOOP
# ==============================================================================
with tab2:
    st.subheader("Airline Tweet Classifier")
    st.write("Pick a held-out tweet or type your own, classify it, and log feedback.")

    tweets_df = load_held_out_tweets()
    input_mode = st.radio(
        "Tweet Source", ["Pick from 30 Held-Out Tweets", "Type a Custom Tweet"], horizontal=True
    )

    true_label = None
    if input_mode == "Pick from 30 Held-Out Tweets" and not tweets_df.empty:
        options = [
            f"#{i+1} [{row['airline']}] {row['text'][:85]}..."
            for i, row in tweets_df.iterrows()
        ]
        selected_idx = st.selectbox(
            "Select a held-out tweet:", range(len(options)), format_func=lambda i: options[i]
        )
        tweet_text = tweets_df.iloc[selected_idx]["text"]
        true_label = tweets_df.iloc[selected_idx]["airline_sentiment"]
        st.info(f"**Selected Tweet:** {tweet_text}")
    else:
        tweet_text = st.text_area(
            "Enter a custom airline tweet:",
            value="@JetBlue smooth boarding and super helpful flight attendants today!",
            height=100,
        )

    c1, c2 = st.columns(2)
    with c1:
        clf_technique_label = st.selectbox(
            "Prompting Technique", list(TECHNIQUES.keys()), key="clf_tech"
        )
    with c2:
        clf_temp = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1, key="clf_temp")

    if st.button("Classify Tweet", type="primary", key="clf_run"):
        if not tweet_text.strip():
            st.warning("Please provide a tweet to classify.")
        else:
            tech_code = TECHNIQUES[clf_technique_label]
            full_prompt = build_tweet_prompt(
                tweet_text,
                technique=tech_code,
                few_shot_examples=load_few_shot_examples(),
            )
            with st.spinner("Classifying with Gemini..."):
                res = call_gemini(
                    prompt=full_prompt,
                    temperature=clf_temp,
                    max_output_tokens=200,
                )

            if res["error"]:
                st.error(f"API Error: {res['error']}")
            else:
                pred_label = parse_sentiment_label(res["text"], technique=tech_code)
                st.session_state["last_clf"] = {
                    "technique": tech_code,
                    "technique_label": clf_technique_label,
                    "tweet_text": tweet_text,
                    "full_prompt": full_prompt,
                    "raw_output": res["text"],
                    "pred_label": pred_label,
                    "true_label": true_label,
                    "latency_sec": res["latency_sec"],
                    "total_tokens": res["total_tokens"],
                }

    # Display latest classification result + feedback form
    if "last_clf" in st.session_state:
        last = st.session_state["last_clf"]
        st.divider()

        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Sentiment", last["pred_label"].upper())
        if last["true_label"]:
            match_text = "✅ Correct" if last["pred_label"] == last["true_label"] else "❌ Mismatch"
            r2.metric("Ground Truth", f"{last['true_label'].upper()} ({match_text})")
        else:
            r2.metric("Ground Truth", "Custom Tweet")
        r3.metric("Latency / Tokens", f"{last['latency_sec']}s | {last['total_tokens']} tok")

        st.markdown("**Raw Model Output:**")
        st.code(last["raw_output"], language="text")

        with st.expander("🔍 Inspect Full Prompt Sent"):
            st.text(last["full_prompt"])

        # Feedback Form
        st.markdown("### 📝 Rate This Output (Feedback Loop)")
        with st.form("feedback_form"):
            fb_col1, fb_col2 = st.columns(2)
            with fb_col1:
                reviewer_name = st.text_input("Your Name (or Classmate Name)", value="Krish Desai")
                rating_choice = st.radio(
                    "Was this prediction helpful / accurate?",
                    ["positive", "negative"],
                    format_func=lambda x: "👍 Positive (Good)" if x == "positive" else "👎 Negative (Needs Improvement)",
                    horizontal=True,
                )
            with fb_col2:
                fb_comment = st.text_input(
                    "Optional Comment (e.g., missed sarcasm, wrong JSON format)",
                    value="",
                )

            submitted = st.form_submit_button("Save Rating to feedback.csv")
            if submitted:
                save_feedback_row(
                    csv_path=FEEDBACK_PATH,
                    technique=last["technique"],
                    input_text=last["tweet_text"],
                    model_output=last["raw_output"],
                    predicted_label=last["pred_label"],
                    rating=rating_choice,
                    reviewer=reviewer_name,
                    comment=fb_comment,
                )
                st.success("Saved! Check the Feedback Dashboard tab to see updated stats.")

# ==============================================================================
# TAB 3: FEEDBACK DASHBOARD
# ==============================================================================
with tab3:
    st.subheader("Feedback Dashboard")
    fb_df = load_feedback_df()

    if fb_df.empty:
        st.info(
            "No ratings logged yet. Go to the **Tweet Classifier** tab, classify a tweet, "
            "and submit a 👍 or 👎 rating to populate `results/feedback.csv`."
        )
    else:
        total_ratings = len(fb_df)
        pos_count = int((fb_df["rating"] == "positive").sum())
        pos_rate = round((pos_count / total_ratings) * 100, 1)
        unique_reviewers = fb_df["reviewer"].nunique()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Ratings", total_ratings)
        k2.metric("Positive Ratings", pos_count)
        k3.metric("Overall Positive Rate", f"{pos_rate}%")
        k4.metric("Unique Reviewers", unique_reviewers)

        st.markdown("### Positive Rate by Prompting Technique")
        summary = (
            fb_df.groupby("technique")["rating"]
            .agg(
                total="count",
                positive=lambda s: int((s == "positive").sum()),
            )
            .reset_index()
        )
        summary["positive_rate_pct"] = (summary["positive"] / summary["total"] * 100).round(1)
        st.dataframe(summary, use_container_width=True)

        st.bar_chart(summary.set_index("technique")["positive_rate_pct"])

        st.markdown("### All Recorded Feedback")
        st.dataframe(fb_df.iloc[::-1], use_container_width=True)

        csv_bytes = fb_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download feedback.csv",
            data=csv_bytes,
            file_name="feedback.csv",
            mime="text/csv",
        )

# ==============================================================================
# TAB 4: ABOUT
# ==============================================================================
with tab4:
    st.subheader("About Prompt Lab (GenAI PR 1)")
    st.markdown(
        f"""
        **Prompt Lab** is a hands-on Generative AI evaluation and feedback application built for
        **Red & White Skill Education — Generative AI (PR 1)**.

        - **Author:** Krish Desai (GRID: `10061`)
        - **Primary Model:** `{get_model_id()}` *(verified on {MODEL_CHECKED_DATE})*
        - **Dataset:** 30 held-out tweets (`10 negative`, `10 neutral`, `10 positive`, `random_state=42`)
          from Kaggle's *Twitter US Airline Sentiment* dataset.
        - **Security:** API keys are stored strictly in a local `.env` file (listed in `.gitignore`)
          and loaded via `python-dotenv`—never hardcoded or displayed.

        ### How the Feedback Loop Works
        1. **Generate:** A user or classmate runs a tweet through one of the 5 prompting techniques.
        2. **Evaluate:** The user inspects the predicted label and exact prompt, then submits a 👍 or 👎 rating + comment.
        3. **Log:** Every rating is appended to `results/feedback.csv`.
        4. **Analyze:** The Feedback Dashboard computes positive rates per technique to spot the weakest prompt.
        5. **Improve:** We inspect negative ratings, refine the prompt instructions, and re-test before vs. after.
        """
    )
