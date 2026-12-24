"""
app.py
PR 2 Deliverable: Multi-Provider AI Toolkit (Streamlit App)

Sidebar: Provider switcher (Gemini / Groq / optional OpenAI), temperature, live call log summary
Tab 1: WhatsApp Reply Assistant (3 reply options + incoming sentiment)
Tab 2: JSON Dataset Generator (validated downloadable JSON array)
Tab 3: Notes Quiz Maker (200-800 word notes -> N MCQs with interactive scoring)
Tab 4: Story Image Creator (Story JSON -> consistent prompts -> Cloudflare FLUX.1 -> Storybook + checkpoint)
Tab 5: Vision & Invoice Extractor (Invoice Extractor with math validation + Image Describer + Doc Analyzer + Compare 2 Images)

Run with: streamlit run app.py
Author: Krish Desai (GRID: 10061)
"""

import json
import os
import pandas as pd
import streamlit as st

from llm_client import (
    DEFAULT_LOG_PATH,
    MODEL_CHECKED_DATE,
    analyze_images,
    chat,
    generate_image_cloudflare,
    get_provider_model,
    get_structured,
    safe_parse_json,
)
from schemas import Invoice, QuizResponse, StoryPlan, WhatsAppReplyResponse

st.set_page_config(
    page_title="Multi-Provider AI Toolkit | GenAI PR 2",
    page_icon="🧰",
    layout="wide",
)

SAMPLE_NOTES_PATH = os.path.join("data", "sample_study_notes.txt")
INVOICE_DIR = os.path.join("data", "invoices")
VISION_DIR = os.path.join("data", "sample_vision_images")
STORY_DIR = os.path.join("results", "story_outputs")
CHECKPOINT_PATH = os.path.join(STORY_DIR, "story_checkpoint.json")


def show_call_metrics(res):
    """Display tokens, latency, retries, and estimated cost below any tool output."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tokens", res.get("total_tokens", 0))
    c2.metric("Latency (s)", f"{res.get('latency_sec', 0.0)}s")
    c3.metric("Retries", res.get("retries", 0))
    c4.metric("Est. Paid Cost", f"${res.get('est_cost_usd', 0.0):.5f}")


def load_calls_log():
    if os.path.isfile(DEFAULT_LOG_PATH) and os.path.getsize(DEFAULT_LOG_PATH) > 0:
        return pd.read_csv(DEFAULT_LOG_PATH)
    return pd.DataFrame()


# ==============================================================================
# SIDEBAR: PROVIDER SWITCHER & LIVE LOG SUMMARY
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Provider Settings")
    provider = st.selectbox(
        "Active LLM Provider",
        ["gemini", "groq", "openai"],
        format_func=lambda p: {
            "gemini": "Google Gemini (Free Tier)",
            "groq": "Groq (Free Tier)",
            "openai": "OpenAI (Optional / Prepaid)",
        }[p],
    )
    default_text_model = get_provider_model(provider, vision=False)
    default_vision_model = get_provider_model(provider, vision=True)

    active_model = st.text_input("Text / JSON Model ID", value=default_text_model)
    active_vision_model = st.text_input("Vision Model ID", value=default_vision_model)
    temperature = st.slider("Temperature", 0.0, 1.2, 0.2, 0.1)

    st.caption(f"Models checked: `{MODEL_CHECKED_DATE}`")
    st.divider()

    st.subheader("📈 Live Call Log")
    log_df = load_calls_log()
    if log_df.empty:
        st.info("No API calls logged yet.")
    else:
        st.metric("Logged Calls", len(log_df))
        st.metric("Success Rate", f"{round(log_df['success'].mean() * 100, 1)}%")
        st.download_button(
            "⬇️ Download calls_log.csv",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name="calls_log.csv",
            mime="text/csv",
        )


# Header
st.title("🧰 Multi-Provider AI Toolkit — GenAI PR 2")
st.caption(
    f"Built by Krish Desai (GRID: 10061) | Active Provider: **{provider.upper()}** (`{active_model}`)"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "💬 WhatsApp Reply Assistant",
        "🧱 JSON Generator",
        "📝 Notes Quiz Maker",
        "🎨 Story Image Creator",
        "🧾 Vision & Invoice Extractor",
    ]
)

# ==============================================================================
# TAB 1: WHATSAPP REPLY ASSISTANT
# ==============================================================================
with tab1:
    st.subheader("💬 WhatsApp Reply Assistant")
    st.write("Analyze an incoming message's sentiment and generate 3 validated reply options.")

    wa_msg = st.text_area(
        "Incoming WhatsApp Message (use made-up messages only):",
        value="Bhaikal morning 9 baje project demo hai, PPT ready hai kya? Mujhe thoda tension ho raha hai.",
        height=100,
    )

    c1, c2, c3, c4 = st.columns(4)
    wa_relation = c1.selectbox("Relationship", ["Friend", "Classmate", "Colleague", "Manager", "Client", "Family"])
    wa_tone = c2.selectbox("Tone", ["Friendly", "Polite", "Professional", "Reassuring", "Humorous", "Direct"])
    wa_lang = c3.selectbox("Language", ["Hinglish", "English", "Hindi", "Gujarati"])
    wa_len = c4.selectbox("Reply Length", ["Short (1 line)", "Medium (2-3 lines)", "Detailed"])

    if st.button("Generate 3 Replies", type="primary", key="wa_btn"):
        if not wa_msg.strip():
            st.warning("Please enter an incoming message.")
        else:
            prompt = (
                f"Analyze this incoming WhatsApp message and write exactly 3 reply options.\n"
                f"Incoming message: {wa_msg}\n"
                f"Relationship: {wa_relation}\n"
                f"Desired tone: {wa_tone}\n"
                f"Reply language: {wa_lang}\n"
                f"Reply length: {wa_len}\n"
                f"Return valid JSON matching the schema."
            )
            with st.spinner(f"Calling {provider} ({active_model})..."):
                res = get_structured(
                    provider=provider,
                    schema_model=WhatsAppReplyResponse,
                    messages=[{"role": "user", "content": prompt}],
                    model=active_model,
                    temperature=temperature,
                    task="whatsapp_reply",
                )

            if res["error"]:
                st.error(res["error"])
            else:
                out = res["data"]
                st.info(f"**Incoming Sentiment:** `{out.incoming_sentiment.upper()}` — {out.sentiment_reason}")
                for idx, opt in enumerate(out.replies, start=1):
                    st.markdown(f"**Option {idx} ({opt.style}):**")
                    st.code(opt.reply_text, language="text")
                show_call_metrics(res)

# ==============================================================================
# TAB 2: JSON DATASET GENERATOR
# ==============================================================================
with tab2:
    st.subheader("🧱 Structured JSON Dataset Generator")
    st.write("Describe any synthetic dataset and row count to get a validated, downloadable JSON array.")

    col_a, col_b = st.columns([3, 1])
    dataset_desc = col_a.text_area(
        "Describe the dataset you want:",
        value="Indian street food items with fields: id, name, city, spice_level (low/medium/high), price_inr",
        height=90,
    )
    row_count = col_b.number_input("Row Count", min_value=1, max_value=20, value=5, step=1)

    if st.button("Generate JSON Array", type="primary", key="json_gen_btn"):
        if not dataset_desc.strip():
            st.warning("Please describe the dataset first.")
        else:
            prompt = (
                f"Generate a synthetic dataset of exactly {int(row_count)} items matching this description:\n"
                f"{dataset_desc}\n\n"
                "Return ONLY a valid JSON object with a single key \"items\" whose value is a JSON array "
                f"of exactly {int(row_count)} objects. No markdown code fences or extra text."
            )
            with st.spinner("Generating & validating JSON..."):
                res = chat(
                    provider=provider,
                    messages=[{"role": "user", "content": prompt}],
                    model=active_model,
                    temperature=temperature,
                    max_tokens=1500,
                    response_format={"type": "json_object"},
                    task="json_generator",
                )

            if res["error"]:
                st.error(res["error"])
            else:
                try:
                    parsed = safe_parse_json(res["text"])
                    items = parsed["items"] if isinstance(parsed, dict) and "items" in parsed else parsed
                    if not isinstance(items, list):
                        raise ValueError("Expected a JSON array of records.")
                    st.success(f"Validated JSON array with {len(items)} records!")
                    st.dataframe(pd.DataFrame(items), use_container_width=True)
                    pretty_json = json.dumps(items, indent=2, ensure_ascii=False)
                    st.download_button(
                        "⬇️ Download dataset.json",
                        data=pretty_json.encode("utf-8"),
                        file_name="generated_dataset.json",
                        mime="application/json",
                    )
                    with st.expander("View Raw JSON"):
                        st.code(pretty_json, language="json")
                    show_call_metrics(res)
                except Exception as exc:
                    st.error(f"JSON parsing/validation failed: {exc}")
                    st.code(res["text"])

# ==============================================================================
# TAB 3: NOTES QUIZ MAKER
# ==============================================================================
with tab3:
    st.subheader("📝 Notes Quiz Maker (Interactive Scoring)")
    st.write("Paste 200–800 words of study notes to generate grounded MCQs with interactive grading.")

    if st.button("Load Sample Study Notes", key="load_notes_btn"):
        if os.path.isfile(SAMPLE_NOTES_PATH):
            with open(SAMPLE_NOTES_PATH, "r", encoding="utf-8") as f:
                st.session_state["quiz_notes_text"] = f.read()

    notes_input = st.text_area(
        "Your Study Notes (200–800 words recommended):",
        value=st.session_state.get("quiz_notes_text", ""),
        height=180,
    )
    word_count = len(notes_input.split())
    st.caption(f"Current word count: **{word_count} words**")

    num_q = st.slider("Number of MCQ Questions", min_value=3, max_value=10, value=5)

    if st.button("Generate Quiz", type="primary", key="quiz_gen_btn"):
        if word_count < 40:
            st.warning("Please paste at least 40+ words (200–800 words recommended) of notes.")
        else:
            prompt = (
                f"Create exactly {num_q} multiple-choice questions strictly answerable from the study notes below.\n"
                "Each question must have 4 options, correct_index (0 to 3), and a short explanation quoting/referencing the notes.\n"
                "Return ONLY valid JSON matching the schema.\n\n"
                f"NOTES:\n{notes_input}"
            )
            with st.spinner("Generating validated quiz..."):
                res = get_structured(
                    provider=provider,
                    schema_model=QuizResponse,
                    messages=[{"role": "user", "content": prompt}],
                    model=active_model,
                    temperature=0.2,
                    max_tokens=1800,
                    task="quiz_maker",
                )
            if res["error"]:
                st.error(res["error"])
            else:
                st.session_state["active_quiz"] = res["data"].model_dump()
                st.session_state["quiz_meta"] = res
                st.success(f"Generated {len(res['data'].questions)} validated MCQs on **{res['data'].topic}**!")

    if "active_quiz" in st.session_state:
        quiz = st.session_state["active_quiz"]
        st.divider()
        st.markdown(f"### Quiz: {quiz['topic']}")
        user_answers = {}
        for i, q in enumerate(quiz["questions"]):
            st.markdown(f"**Q{i+1}. {q['question']}**")
            choice = st.radio(
                f"Select answer for Q{i+1}:",
                options=range(4),
                format_func=lambda idx, opts=q["options"]: f"{['A', 'B', 'C', 'D'][idx]}. {opts[idx]}",
                key=f"quiz_q_{i}",
                label_visibility="collapsed",
            )
            user_answers[i] = choice

        if st.button("Grade My Quiz", type="primary", key="grade_quiz_btn"):
            score = 0
            for i, q in enumerate(quiz["questions"]):
                chosen = user_answers[i]
                correct = q["correct_index"]
                if chosen == correct:
                    score += 1
                    st.success(f"Q{i+1}: ✅ Correct! — {q['explanation']}")
                else:
                    st.error(
                        f"Q{i+1}: ❌ Incorrect. Correct answer: **{q['options'][correct]}** — {q['explanation']}"
                    )
            total_q = len(quiz["questions"])
            st.metric("Final Score", f"{score} / {total_q} ({round(score / total_q * 100, 1)}%)")

        if "quiz_meta" in st.session_state:
            show_call_metrics(st.session_state["quiz_meta"])

# ==============================================================================
# TAB 4: STORY IMAGE CREATOR (CHAINED PIPELINE + CHECKPOINT)
# ==============================================================================
with tab4:
    st.subheader("🎨 Story Image Creator (Chained Pipeline + Cloudflare FLUX.1)")
    st.write("Chain: Idea + Style → Validated Story JSON → Consistent Character Prompts → Cloudflare FLUX.1 PNGs → Storybook.")

    col_s1, col_s2, col_s3 = st.columns([2, 1, 1])
    story_idea = col_s1.text_input(
        "Story Idea:",
        value="A curious young robot in Surat learns how to fly a colorful kite during Uttarayan.",
    )
    story_style = col_s2.selectbox(
        "Visual Style",
        ["Warm watercolor storybook illustration", "3D Pixar-style animated film", "Vibrant anime illustration", "Clean flat vector art"],
    )
    num_scenes = col_s3.selectbox("Scenes", [3, 4], index=0)

    resume_clicked = st.button("🔄 Resume Last Checkpoint", key="resume_story_btn")
    run_clicked = st.button("✨ Generate Full Storybook", type="primary", key="run_story_btn")

    if resume_clicked:
        if os.path.isfile(CHECKPOINT_PATH):
            with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
                st.session_state["storybook"] = json.load(f)
            st.success("Loaded saved story checkpoint!")
        else:
            st.warning("No saved checkpoint found yet.")

    if run_clicked:
        os.makedirs(STORY_DIR, exist_ok=True)
        with st.status("Running multi-step Story Chain...", expanded=True) as status:
            st.write("Step 1/3: Generating validated Story JSON with consistent character guide...")
            story_prompt = (
                f"Create a {num_scenes}-scene children's story based on this idea: {story_idea}\n"
                f"Visual style: {story_style}\n"
                "Define one clear `character_description` (exact colors, clothes, appearance) and repeat that "
                "EXACT character description inside EVERY scene's `image_prompt` along with the visual style.\n"
                "Return ONLY valid JSON matching the schema."
            )
            plan_res = get_structured(
                provider=provider,
                schema_model=StoryPlan,
                messages=[{"role": "user", "content": story_prompt}],
                model=active_model,
                temperature=0.5,
                max_tokens=1500,
                task="story_plan",
            )
            if plan_res["error"]:
                status.update(label="Step 1 failed!", state="error")
                st.error(plan_res["error"])
            else:
                plan_data = plan_res["data"].model_dump()
                plan_data["image_paths"] = []
                plan_data["image_errors"] = []

                # Save checkpoint after Step 1 so the chain can resume!
                with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
                    json.dump(plan_data, f, indent=2)
                st.write("✅ Step 1 complete & checkpoint saved (`story_checkpoint.json`).")

                st.write("Step 2/3: Generating scene images via Cloudflare Workers AI (FLUX.1 schnell)...")
                for sc in plan_data["scenes"]:
                    sc_num = sc["scene_number"]
                    out_png = os.path.join(STORY_DIR, f"scene_{sc_num}.png")
                    full_img_prompt = (
                        f"{sc['image_prompt']} | Main character: {plan_data['character_description']} | Style: {plan_data['style']}"
                    )
                    st.write(f"  - Generating Scene {sc_num}: *{sc['title']}* ...")
                    img_res = generate_image_cloudflare(full_img_prompt, out_png, max_retries=2)
                    plan_data["image_paths"].append(img_res["path"])
                    plan_data["image_errors"].append(img_res["error"])

                    # Update checkpoint after every scene
                    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
                        json.dump(plan_data, f, indent=2)

                st.session_state["storybook"] = plan_data
                st.session_state["story_meta"] = plan_res
                status.update(label="Storybook complete!", state="complete")

    if "storybook" in st.session_state:
        sb = st.session_state["storybook"]
        st.divider()
        st.markdown(f"## 📖 {sb['title']}")
        st.caption(f"**Style:** {sb['style']} | **Consistent Character:** {sb['character_description']}")
        for idx, sc in enumerate(sb["scenes"]):
            c_img, c_txt = st.columns([1, 1])
            img_path = sb["image_paths"][idx] if idx < len(sb.get("image_paths", [])) else None
            if img_path and os.path.isfile(img_path):
                c_img.image(img_path, caption=f"Scene {sc['scene_number']}: {sc['title']}", use_container_width=True)
            c_txt.markdown(f"### Scene {sc['scene_number']}: {sc['title']}")
            c_txt.write(sc["narration"])
            with c_txt.expander("Image Prompt Used"):
                c_txt.text(sc["image_prompt"])
            err = sb["image_errors"][idx] if idx < len(sb.get("image_errors", [])) else None
            if err:
                c_txt.warning(f"Used placeholder fallback ({err})")

# ==============================================================================
# TAB 5: VISION TOOLS & INVOICE EXTRACTOR
# ==============================================================================
with tab5:
    st.subheader("🧾 Vision AI & Invoice Extractor")
    vision_mode = st.radio(
        "Choose Vision Tool:",
        ["Invoice Extractor (Project 3)", "Image Describer (3 Levels + Alt Text)", "Document Analyzer", "Compare 2 Images"],
        horizontal=True,
    )

    if vision_mode == "Invoice Extractor (Project 3)":
        st.write("Extracts structured `Invoice` JSON, validates `sum(lines) == subtotal` and `subtotal + tax == total` (±0.01), flags math failures, and exports CSV.")

        inv_source = st.radio("Invoice Source", ["Pick Sample Invoice (data/invoices/)", "Upload Invoice PNG/JPG"], horizontal=True)
        inv_bytes_or_path = None
        inv_label = ""

        if inv_source == "Pick Sample Invoice (data/invoices/)":
            sample_files = sorted(f for f in os.listdir(INVOICE_DIR) if f.endswith((".png", ".jpg", ".jpeg"))) if os.path.isdir(INVOICE_DIR) else []
            if sample_files:
                chosen_inv = st.selectbox("Select sample invoice:", sample_files)
                inv_bytes_or_path = os.path.join(INVOICE_DIR, chosen_inv)
                inv_label = chosen_inv
                st.image(inv_bytes_or_path, caption=chosen_inv, width=420)
        else:
            up_inv = st.file_uploader("Upload invoice image", type=["png", "jpg", "jpeg"])
            if up_inv:
                inv_bytes_or_path = up_inv.read()
                inv_label = up_inv.name
                st.image(inv_bytes_or_path, caption=inv_label, width=420)

        if st.button("Extract & Validate Invoice", type="primary", key="inv_btn"):
            if inv_bytes_or_path is None:
                st.warning("Please select or upload an invoice image first.")
            else:
                inv_prompt = (
                    "Extract all fields from this invoice image into valid JSON matching the Invoice schema. "
                    "Ensure every line item has description, quantity, unit_price, line_total, and double-check "
                    "that sum(line_total) == subtotal and subtotal + tax == total."
                )
                with st.spinner(f"Extracting invoice via {provider} ({active_vision_model})..."):
                    res = analyze_images(
                        provider=provider,
                        image_inputs=[inv_bytes_or_path],
                        prompt=inv_prompt,
                        schema_model=Invoice,
                        max_retries=3,
                        model=active_vision_model,
                        task="invoice_extract",
                    )

                if res["error"]:
                    st.error(f"⚠️ FLAGGED FOR HUMAN REVIEW — {res['error']}")
                    with st.expander("Raw Model Output"):
                        st.code(res.get("raw_text", ""))
                else:
                    inv = res["data"]
                    st.success(f"✅ Validated Invoice `{inv.invoice_number}` from **{inv.vendor}** (Math checks passed!)")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Vendor", inv.vendor)
                    m2.metric("Date", inv.date)
                    m3.metric("Subtotal / Tax", f"{inv.currency} {inv.subtotal:.2f} / {inv.tax:.2f}")
                    m4.metric("Total", f"{inv.currency} {inv.total:.2f}")

                    st.dataframe(pd.DataFrame([it.model_dump() for it in inv.line_items]), use_container_width=True)

                    flat_row = {
                        "file": inv_label,
                        "vendor": inv.vendor,
                        "invoice_number": inv.invoice_number,
                        "date": inv.date,
                        "currency": inv.currency,
                        "num_items": len(inv.line_items),
                        "subtotal": inv.subtotal,
                        "tax": inv.tax,
                        "total": inv.total,
                        "needs_human_review": inv.needs_human_review,
                    }
                    csv_data = pd.DataFrame([flat_row]).to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Extracted Invoice CSV",
                        data=csv_data,
                        file_name=f"{os.path.splitext(inv_label)[0]}_extracted.csv",
                        mime="text/csv",
                    )
                    show_call_metrics(res)

    elif vision_mode == "Image Describer (3 Levels + Alt Text)":
        up_img = st.file_uploader("Upload an image (PNG/JPG)", type=["png", "jpg", "jpeg"], key="desc_up")
        if up_img:
            img_bytes = up_img.read()
            st.image(img_bytes, width=400)
            if st.button("Describe Image", type="primary", key="desc_btn"):
                prompt = (
                    "Describe this image at 3 detail levels plus accessible alt text:\n"
                    "1. Brief (1 sentence)\n"
                    "2. Medium (3-4 sentences)\n"
                    "3. Detailed (objects, text, layout, colors)\n"
                    "4. Alt Text (concise screen-reader description under 125 chars)"
                )
                with st.spinner("Analyzing image..."):
                    res = analyze_images(provider, [img_bytes], prompt, model=active_vision_model, task="image_describer")
                if res["error"]:
                    st.error(res["error"])
                else:
                    st.markdown(res["text"])
                    show_call_metrics(res)

    elif vision_mode == "Document Analyzer":
        up_doc = st.file_uploader("Upload a ticket, menu, notice, or sample marksheet", type=["png", "jpg", "jpeg"], key="doc_up")
        doc_qs = st.text_area(
            "Ask 3 questions about this document:",
            value="1. What is the main title or issuer?\n2. What are the key dates, numbers, or prices shown?\n3. Are there any important conditions or notes?",
            height=90,
        )
        if up_doc:
            doc_bytes = up_doc.read()
            st.image(doc_bytes, width=400)
            if st.button("Analyze Document", type="primary", key="doc_btn"):
                prompt = f"Extract the key facts from this document image and then answer these questions:\n{doc_qs}"
                with st.spinner("Reading document..."):
                    res = analyze_images(provider, [doc_bytes], prompt, model=active_vision_model, task="doc_analyzer")
                if res["error"]:
                    st.error(res["error"])
                else:
                    st.markdown(res["text"])
                    show_call_metrics(res)

    elif vision_mode == "Compare 2 Images":
        c_i1, c_i2 = st.columns(2)
        up1 = c_i1.file_uploader("Upload Image 1", type=["png", "jpg", "jpeg"], key="cmp1")
        up2 = c_i2.file_uploader("Upload Image 2", type=["png", "jpg", "jpeg"], key="cmp2")
        if up1 and up2:
            b1, b2 = up1.read(), up2.read()
            c_i1.image(b1, caption="Image 1", use_container_width=True)
            c_i2.image(b2, caption="Image 2", use_container_width=True)
            if st.button("Compare Both Images", type="primary", key="cmp_btn"):
                prompt = "Compare Image 1 and Image 2: list 3 similarities, 3 key differences, and any text or numeric changes."
                with st.spinner("Comparing images..."):
                    res = analyze_images(provider, [b1, b2], prompt, model=active_vision_model, task="compare_2_images")
                if res["error"]:
                    st.error(res["error"])
                else:
                    st.markdown(res["text"])
                    show_call_metrics(res)
