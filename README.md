# Interview Transcription Pipeline

A local-only web app for transcribing interview audio, cleaning up the transcript with an LLM, and generating a summary — all on your machine, no cloud APIs, no accounts.

**Stack:** Python · Streamlit · faster-whisper · Ollama

---

## What it does

1. You drag and drop an audio file into the browser UI.
2. **Whisper** transcribes the audio locally.
3. **Ollama (LLM pass 1):** Cleans and restructures the raw transcript into a readable, speaker-labeled interview format (Interviewer / Interviewee).
4. **Ollama (LLM pass 2):** Summarizes the cleaned transcript.
5. Both outputs are displayed in the UI, downloadable, and saved to disk in both `.md` and `.txt` formats.

---

## Architecture

```
app.py                    ← Streamlit UI and pipeline orchestration
src/
  transcriber.py          ← faster-whisper transcription
  llm.py                  ← Ollama API calls, chunking, hierarchical summarization
  output.py               ← File saving, markdown-to-plaintext conversion
prompts/
  cleanup_prompt.txt      ← Editable prompt for the cleanup LLM pass
  summary_prompt.txt      ← Editable prompt for the summarization LLM pass
outputs/
  YYYYMMDD_HHMMSS/        ← One folder per pipeline run
    raw_transcript.txt
    cleaned_transcript.md
    cleaned_transcript.txt
    summary.md
    summary.txt
    metadata.json
.env.example              ← Config template
requirements.txt
```

---

## Prerequisites

### 1. Python 3.9+

Check: `python3 --version`

### 2. Ollama

Install from https://ollama.com and start the server:

```bash
ollama serve
```

Pull a model (llama3.2 is the default):

```bash
ollama pull llama3.2
```

Other good options: `mistral`, `gemma2:9b`, `llama3.1:8b`

### 3. faster-whisper

This is installed automatically in the next step via `pip`. No separate binary download needed. Whisper model weights (~150MB for `base`, ~460MB for `small`) are downloaded from Hugging Face on first use.

---

## Install

```bash
# 1. Clone or download this project, then navigate into it
cd audioTranscription

# 2. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Copy the example config (optional — defaults work out of the box)
cp .env.example .env
```

---

## Run

```bash
# Make sure your virtualenv is active and Ollama is running
ollama serve &          # or run in a separate terminal

streamlit run app.py
```

Open your browser to **http://localhost:8501**

---

## First run: Whisper model download

The first time you transcribe, faster-whisper automatically downloads the selected Whisper model. This is a one-time download:

| Model     | Size   | Speed (relative) | Quality   |
|-----------|--------|------------------|-----------|
| tiny      | ~75MB  | fastest          | basic     |
| base      | ~150MB | fast             | decent    |
| small     | ~460MB | moderate         | good      |
| medium    | ~1.5GB | slower           | very good |
| large-v3  | ~3GB   | slow             | best      |

**Recommendation:** Start with `base` to check the pipeline, then switch to `small` or `medium` for real interviews.

Models are cached at `~/.cache/huggingface/hub/` and only downloaded once.

---

## How to change the Ollama model

In the sidebar under **Configuration**, edit the **Ollama Model** field. You can type any model name you have pulled.

To see what models you have:
```bash
ollama list
```

To pull a new model:
```bash
ollama pull mistral
```

---

## How to edit prompts

**In the UI:** Edit the text areas in the **Prompts** section and click **Save Prompts**. Changes are written to disk and will persist across restarts.

**On disk:** Edit `prompts/cleanup_prompt.txt` and `prompts/summary_prompt.txt` directly in any text editor. Changes are loaded on each app start.

---

## How to choose markdown vs txt output

In the sidebar under **Export Formats**, select your preferred format for the transcript and summary independently.

- **markdown** — preserves speaker labels as bold headers, sections, bullet points. Best for pasting into Notion (which renders markdown).
- **txt** — plain text with markdown formatting stripped. Best for pasting into plain editors or word processors.

Both `.md` and `.txt` versions are always saved to disk regardless of your UI selection. The UI selector only affects what is displayed and what the download buttons produce.

---

## Output files

Each pipeline run creates a folder at `outputs/YYYYMMDD_HHMMSS/`:

| File                      | Contents                                          |
|---------------------------|---------------------------------------------------|
| `raw_transcript.txt`      | Raw Whisper output, one segment per line          |
| `cleaned_transcript.md`   | LLM-cleaned, speaker-labeled transcript           |
| `cleaned_transcript.txt`  | Plain-text version of cleaned transcript          |
| `summary.md`              | LLM summary (markdown)                            |
| `summary.txt`             | Plain-text version of summary                     |
| `metadata.json`           | Model names, timing, chunk counts, input filename |

---

## Configuration

Copy `.env.example` to `.env` and edit:

| Variable          | Default                    | Description                              |
|-------------------|----------------------------|------------------------------------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434`   | Ollama server URL                        |
| `OLLAMA_MODEL`    | `llama3.2`                 | Model used for both LLM passes           |
| `WHISPER_MODEL`   | `base`                     | Whisper model size                       |
| `CHUNK_SIZE`      | `6000`                     | Max chars per LLM call                   |
| `OUTPUT_DIR`      | `outputs`                  | Directory for output folders             |

All settings can also be changed in the UI sidebar without touching `.env`.

---

## Chunking

For long recordings (30+ minute interviews), transcripts may exceed your model's context window.

**Cleanup pass:** The raw transcript segments are split into chunks of at most `CHUNK_SIZE` characters, always on Whisper segment boundaries (never mid-sentence). Each chunk is cleaned independently and results are joined.

**Summarization pass:** If the cleaned transcript fits in one call, it is sent directly. If not, a hierarchical strategy is used: each chunk is summarized independently, then the partial summaries are combined into a final summary.

Set `CHUNK_SIZE` lower (e.g. `4000`) if your model has a small context window, or higher (e.g. `12000`) if it supports long contexts.

---

## Troubleshooting

**"Cannot connect to Ollama"**
→ Run `ollama serve` in a terminal and try again.

**"Model X not found in Ollama"**
→ Run `ollama pull <model-name>`, e.g. `ollama pull llama3.2`

**"faster-whisper is not installed"**
→ Run `pip install faster-whisper` inside your virtual environment.

**Transcription is slow**
→ Switch to a smaller Whisper model (e.g. `tiny` or `base`). By default the app runs on CPU with int8 quantization, which is fast enough for most interviews.

**LLM output is truncated or cuts off**
→ Reduce `CHUNK_SIZE` in the sidebar or `.env`. The model may be hitting its context limit.

**LLM output is garbled / low quality**
→ Try a larger or more capable Ollama model (`mistral`, `llama3.1:8b`, `gemma2:9b`).

**Port 8501 already in use**
→ `streamlit run app.py --server.port 8502`

**"ModuleNotFoundError: No module named 'src'"**
→ Make sure you're running `streamlit run app.py` from the project root directory, not from inside `src/`.

---

## Supported audio formats

MP3, WAV, M4A, FLAC, OGG, AAC, WEBM, MP4. Uses ffmpeg internally (faster-whisper depends on it). If you get a format error, install ffmpeg:
```bash
brew install ffmpeg       # macOS
# sudo apt install ffmpeg  # Ubuntu/Debian
```

---

## Future upgrade ideas

- **Speaker diarization:** Use pyannote.audio to detect actual speaker identity from audio, enabling true multi-speaker labeling beyond LLM inference.
- **Ollama model selector dropdown:** Auto-populate from `ollama list` instead of a free-text field.
- **Direct Notion export:** Use Notion API to push outputs directly to a page.
- **Streaming LLM output:** Use Ollama's streaming API to show the cleanup/summary as it generates.
- **Separate models per pass:** Use a faster/smaller model for cleanup and a larger one for summarization.
- **Prompt versioning:** Track prompt changes with timestamps.
- **GPU acceleration:** Set `device="cuda"` in `transcriber.py` for Nvidia GPUs, or `device="auto"` to detect.
- **Apple Silicon MPS:** faster-whisper may support Metal acceleration in future versions.
