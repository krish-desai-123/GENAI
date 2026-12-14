"""
hello_streamlit.py
Task 1 deliverable: A simple Hello Streamlit app using widgets,
st.session_state, and a live Gemini API call via llm_utils.py.

Run with: streamlit run hello_streamlit.py
Author: Krish Desai (GRID: 10061)
"""

import streamlit as st
from llm_utils import call_gemini, get_model_id

st.set_page_config(page_title="Hello Gemini - PR 1", page_icon="👋")

st.title("👋 Hello Streamlit + Gemini")
st.caption(f"Task 1 Warmup App | Active Model: `{get_model_id()}`")

# Keep chat/prompt history in session_state
if "history" not in st.session_state:
    st.session_state.history = []

user_prompt = st.text_input(
    "Ask Gemini anything:",
    value="Explain what a prompt is in 2 simple sentences.",
)
temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.4, step=0.1)

if st.button("Send to Gemini", type="primary"):
    if not user_prompt.strip():
        st.warning("Please type a prompt first.")
    else:
        with st.spinner("Calling Gemini..."):
            result = call_gemini(prompt=user_prompt, temperature=temperature)

        if result["error"]:
            st.error(f"API Error: {result['error']}")
        else:
            st.session_state.history.append(
                {
                    "prompt": user_prompt,
                    "reply": result["text"],
                    "tokens": result["total_tokens"],
                    "latency": result["latency_sec"],
                }
            )

# Show saved responses from session_state
if st.session_state.history:
    st.subheader("Session History")
    for idx, item in enumerate(reversed(st.session_state.history), start=1):
        st.markdown(f"**{idx}. Prompt:** {item['prompt']}")
        st.write(item["reply"])
        st.caption(f"Total tokens: {item['tokens']} | Latency: {item['latency']}s")
        st.divider()
