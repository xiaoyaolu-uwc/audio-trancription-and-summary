"""
Interview Transcription Pipeline
Local-only: Whisper (faster-whisper) + Ollama
Run: streamlit run app.py
"""

import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.llm import check_ollama, cleanup_transcript, summarize_transcript
from src.output import save_outputs, to_plain_text
from src.transcriber import load_model, transcribe


@st.cache_resource(show_spinner="Loading Whisper model…")
def get_whisper_model(model_name: str):
    """
    Load the Whisper model once and cache it for the lifetime of the app.
    Keyed by model_name so switching models loads fresh but reuses the same
    model across repeated pipeline runs.
    """
    return load_model(model_name)

load_dotenv()

# ── Defaults (overridable via .env) ───────────────────────────────────────────
OLLAMA_URL    = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL  = os.getenv("OLLAMA_MODEL",    "llama3.2")
WHISPER_MODEL = os.getenv("WHISPER_MODEL",   "base")
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",  "6000"))
OUTPUT_DIR    = os.getenv("OUTPUT_DIR",      "outputs")

PROMPTS_DIR         = Path("prompts")
CLEANUP_PROMPT_FILE = PROMPTS_DIR / "cleanup_prompt.txt"
SUMMARY_PROMPT_FILE = PROMPTS_DIR / "summary_prompt.txt"

WHISPER_MODELS = [
    "tiny", "tiny.en",
    "base", "base.en",
    "small", "small.en",
    "medium", "medium.en",
    "large-v2", "large-v3",
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_prompt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def save_prompt_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Interview Transcription", layout="wide")
st.title("Interview Transcription Pipeline")
st.caption("Local-only · Whisper + Ollama · No cloud APIs")

# ── Session state ─────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")

    ollama_url = st.text_input("Ollama Base URL", value=OLLAMA_URL)
    ollama_model = st.text_input(
        "Ollama Model",
        value=OLLAMA_MODEL,
        help="e.g. llama3.2, mistral, gemma2:9b",
    )

    default_whisper_idx = (
        WHISPER_MODELS.index(WHISPER_MODEL) if WHISPER_MODEL in WHISPER_MODELS else 2
    )
    whisper_model = st.selectbox(
        "Whisper Model",
        WHISPER_MODELS,
        index=default_whisper_idx,
        help="'base' is fast and decent. 'small' or 'medium' give better quality.",
    )

    chunk_size = st.number_input(
        "Chunk size (chars)",
        value=CHUNK_SIZE,
        min_value=1000,
        max_value=20000,
        step=500,
        help="Max characters sent to Ollama per call. Longer = fewer calls but may exceed context.",
    )

    st.divider()
    st.subheader("Export Formats")
    transcript_fmt = st.radio("Transcript format", ["markdown", "txt"], horizontal=True)
    summary_fmt    = st.radio("Summary format",    ["markdown", "txt"], horizontal=True)

    st.divider()
    st.caption(f"Outputs saved to: `{OUTPUT_DIR}/YYYYMMDD_HHMMSS/`")

# ── Prompts ───────────────────────────────────────────────────────────────────
st.header("Prompts")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Cleanup / Restructuring")
    cleanup_prompt = st.text_area(
        "cleanup_prompt",
        value=load_prompt(CLEANUP_PROMPT_FILE),
        height=200,
        label_visibility="collapsed",
    )

with col2:
    st.subheader("Summarization")
    summary_prompt = st.text_area(
        "summary_prompt",
        value=load_prompt(SUMMARY_PROMPT_FILE),
        height=200,
        label_visibility="collapsed",
    )

if st.button("Save Prompts"):
    save_prompt_file(CLEANUP_PROMPT_FILE, cleanup_prompt)
    save_prompt_file(SUMMARY_PROMPT_FILE, summary_prompt)
    st.success("Prompts saved to disk.")

# ── Upload ────────────────────────────────────────────────────────────────────
st.divider()
st.header("Upload Audio")
uploaded = st.file_uploader(
    "Drag and drop an audio file, or click to browse",
    type=["mp3", "mp4", "wav", "m4a", "ogg", "flac", "webm", "aac"],
    help="Supports MP3, WAV, M4A, FLAC, OGG, AAC, and more.",
)

# ── Run Pipeline ──────────────────────────────────────────────────────────────
if st.button("Run Pipeline", type="primary", disabled=(uploaded is None)):

    # Pre-flight: check Ollama before doing any work
    ollama_ok, ollama_err = check_ollama(ollama_url, ollama_model)
    if not ollama_ok:
        st.error(ollama_err)
        st.stop()

    t0 = time.time()

    with st.status("Running pipeline...", expanded=True) as status:

        # Save uploaded bytes to a temp file so Whisper can read it
        suffix = Path(uploaded.name).suffix or ".audio"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name

            # ── Step 1: Transcription ──────────────────────────────────────
            st.write(f"Transcribing with Whisper (`{whisper_model}`)…")
            model = get_whisper_model(whisper_model)
            raw_transcript, segments = transcribe(tmp_path, model=model)
            st.write(
                f"Transcription complete: {len(segments)} segments, "
                f"{len(raw_transcript):,} chars."
            )

            # ── Step 2: Cleanup pass ───────────────────────────────────────
            st.write("Running transcript cleanup pass (Ollama)…")
            cleaned_transcript, n_cleanup = cleanup_transcript(
                segments,
                cleanup_prompt,
                ollama_model,
                ollama_url,
                chunk_size=chunk_size,
                progress_cb=lambda msg: st.write(f"  {msg}"),
            )
            st.write(
                f"Cleanup complete: {n_cleanup} chunk(s), "
                f"{len(cleaned_transcript):,} chars."
            )

            # ── Step 3: Summarization pass ─────────────────────────────────
            st.write("Running summarization pass (Ollama)…")
            summary, n_summary = summarize_transcript(
                cleaned_transcript,
                summary_prompt,
                ollama_model,
                ollama_url,
                chunk_size=chunk_size,
                progress_cb=lambda msg: st.write(f"  {msg}"),
            )
            st.write(f"Summarization complete: {n_summary} chunk(s).")

            # ── Step 4: Save outputs ───────────────────────────────────────
            elapsed = round(time.time() - t0, 1)
            metadata = {
                "input_filename":        uploaded.name,
                "ollama_model":          ollama_model,
                "whisper_model":         whisper_model,
                "transcript_export_fmt": transcript_fmt,
                "summary_export_fmt":    summary_fmt,
                "n_segments":            len(segments),
                "raw_chars":             len(raw_transcript),
                "cleaned_chars":         len(cleaned_transcript),
                "summary_chars":         len(summary),
                "n_cleanup_chunks":      n_cleanup,
                "n_summary_chunks":      n_summary,
                "chunk_size":            chunk_size,
                "elapsed_seconds":       elapsed,
                "timestamp":             datetime.now().isoformat(),
            }
            out_dir = save_outputs(
                OUTPUT_DIR, raw_transcript, cleaned_transcript, summary, metadata
            )
            st.write(f"Saved to `{out_dir}`")

            status.update(
                label=f"Done in {elapsed}s — outputs in {out_dir}",
                state="complete",
            )

            st.session_state.results = {
                "raw_transcript":     raw_transcript,
                "cleaned_transcript": cleaned_transcript,
                "summary":            summary,
                "metadata":           metadata,
                "out_dir":            out_dir,
                "transcript_fmt":     transcript_fmt,
                "summary_fmt":        summary_fmt,
            }

        except ImportError as e:
            status.update(label="Missing dependency", state="error")
            st.error(
                f"**{e}**\n\n"
                "Install faster-whisper:\n```\npip install faster-whisper\n```"
            )
        except Exception as e:
            status.update(label="Pipeline failed", state="error")
            st.error(f"**Error:** {e}")
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

# ── Results ───────────────────────────────────────────────────────────────────
if st.session_state.results:
    r = st.session_state.results
    m = r["metadata"]

    st.divider()
    st.header("Results")
    st.caption(
        f"File: `{m['input_filename']}` · "
        f"Ollama model: `{m['ollama_model']}` · "
        f"Whisper: `{m['whisper_model']}` · "
        f"Elapsed: {m['elapsed_seconds']}s · "
        f"Saved: `{r['out_dir']}`"
    )

    tab1, tab2, tab3 = st.tabs(["Cleaned Transcript", "Summary", "Raw Transcript"])

    with tab1:
        fmt = r["transcript_fmt"]
        content = (
            r["cleaned_transcript"]
            if fmt == "markdown"
            else to_plain_text(r["cleaned_transcript"])
        )
        st.text_area(
            "Cleaned Transcript",
            value=content,
            height=520,
            label_visibility="collapsed",
        )
        st.download_button(
            f"Download cleaned_transcript.{fmt}",
            data=content,
            file_name=f"cleaned_transcript.{fmt}",
            mime="text/plain",
        )

    with tab2:
        fmt = r["summary_fmt"]
        content = (
            r["summary"]
            if fmt == "markdown"
            else to_plain_text(r["summary"])
        )
        st.text_area(
            "Summary",
            value=content,
            height=420,
            label_visibility="collapsed",
        )
        st.download_button(
            f"Download summary.{fmt}",
            data=content,
            file_name=f"summary.{fmt}",
            mime="text/plain",
        )

    with tab3:
        st.text_area(
            "Raw Transcript",
            value=r["raw_transcript"],
            height=420,
            label_visibility="collapsed",
        )
        st.download_button(
            "Download raw_transcript.txt",
            data=r["raw_transcript"],
            file_name="raw_transcript.txt",
            mime="text/plain",
        )
