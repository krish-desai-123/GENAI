# Automated Content Engine for YouTube (Gemini)

Turns a video's audio or transcript into an English blog post, Hindi version,
SEO title and description, 5 takeaways, social captions and a thumbnail prompt.

## Setup (Python 3.10 or newer)

1. Unzip, then open a terminal in the `content-engine` folder.
2. Create an environment:
   - Windows: `python -m venv .venv` then `.venv\Scripts\activate`
   - Mac/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. Get a key at https://aistudio.google.com/apikey
5. Copy `.env.example`, rename the copy to `.env`, and paste your key into it.

## Run

    python content_engine.py --demo
    python content_engine.py --audio audio/myvideo.mp3
    python content_engine.py --transcript mytranscript.txt

Or run `jupyter notebook content_engine.ipynb` and run the cells top to bottom.
Results appear in `content_output/<video-slug>/`.

## Troubleshooting

- **429 error:** you hit a free-tier limit. Wait, or set `GEMINI_MODEL=gemini-3.5-flash-lite` in `.env`.
- **404 model error:** model names change. Pick a current one in Google AI Studio and put it in `.env`.
- **Privacy:** Google may use free-tier data to improve its products, so avoid private recordings.
- Check the generated text before publishing, especially the Hindi.
