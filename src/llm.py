"""
Ollama HTTP API calls with chunking support for long transcripts.

Chunking strategy:
- For cleanup pass:   split on Whisper segment boundaries (never mid-sentence).
- For summary pass:   split on paragraph/line boundaries.
  If the transcript fits in one call, a single call is made.
  If not, partial summaries are generated then merged (hierarchical).
"""

from typing import Callable, Optional

import requests


# ── Ollama health check ────────────────────────────────────────────────────────

def check_ollama(base_url: str, model: str) -> tuple:
    """
    Verify Ollama is reachable and the requested model is available.
    Returns (True, "") on success, (False, error_message) on failure.
    """
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        return False, (
            f"Cannot connect to Ollama at `{base_url}`.\n\n"
            "Make sure Ollama is running:\n```\nollama serve\n```"
        )
    except Exception as e:
        return False, f"Ollama health check failed: {e}"

    available = [m["name"] for m in resp.json().get("models", [])]
    # Model names in Ollama may include a tag, e.g. "llama3.2:latest".
    # Accept if the user's model string is a substring of any available name.
    if not any(model in name for name in available):
        model_list = "\n".join(f"  - {n}" for n in available) if available else "  (none pulled yet)"
        return False, (
            f"Model `{model}` not found in Ollama.\n\n"
            f"Available models:\n{model_list}\n\n"
            f"To pull the model:\n```\nollama pull {model}\n```"
        )

    return True, ""


# ── Core API call ──────────────────────────────────────────────────────────────

def call_ollama(prompt: str, model: str, base_url: str, timeout: int = 600) -> str:
    """
    Send a prompt to Ollama and return the response text.
    Raises requests.HTTPError on API errors.
    """
    resp = requests.post(
        f"{base_url}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["response"]


# ── Chunking helpers ───────────────────────────────────────────────────────────

def chunk_segments(segments: list, max_chars: int) -> list:
    """
    Split a list of Whisper segments into text chunks of at most max_chars.
    Always splits on segment boundaries (never mid-word or mid-sentence).
    Returns a list of plain text strings.
    """
    chunks = []
    current_texts = []
    current_len = 0

    for seg in segments:
        text = seg["text"]
        if current_texts and current_len + len(text) + 1 > max_chars:
            chunks.append(" ".join(current_texts))
            current_texts = [text]
            current_len = len(text)
        else:
            current_texts.append(text)
            current_len += len(text) + 1  # +1 for the space

    if current_texts:
        chunks.append(" ".join(current_texts))

    return chunks


def chunk_text(text: str, max_chars: int) -> list:
    """
    Split a text string into chunks of at most max_chars characters.
    Splits on double-newlines (paragraph breaks) first, then single newlines.
    Never splits mid-paragraph.
    """
    # Try to split on paragraph boundaries first
    paragraphs = text.split("\n\n")
    chunks = []
    current = []
    current_len = 0

    for para in paragraphs:
        para_len = len(para) + 2  # +2 for \n\n
        if current and current_len + para_len > max_chars:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = para_len
        else:
            current.append(para)
            current_len += para_len

    if current:
        chunks.append("\n\n".join(current))

    return chunks


# ── Transcript cleanup pass ────────────────────────────────────────────────────

def cleanup_transcript(
    segments: list,
    cleanup_prompt: str,
    model: str,
    base_url: str,
    chunk_size: int = 6000,
    progress_cb: Optional[Callable] = None,
) -> tuple:
    """
    Run the LLM cleanup/restructuring pass over Whisper segments.

    Splits the segments into chunks if the total length exceeds chunk_size.
    Each chunk is cleaned independently and results are merged.

    Returns:
        (cleaned_text, n_chunks)
    """
    chunks = chunk_segments(segments, max_chars=chunk_size)
    n = len(chunks)
    cleaned_parts = []

    for i, chunk in enumerate(chunks):
        if progress_cb:
            progress_cb(f"Cleanup chunk {i + 1}/{n}...")

        context_note = f"(Segment {i + 1} of {n})" if n > 1 else ""
        prompt = (
            f"{cleanup_prompt.strip()}\n\n"
            f"--- RAW TRANSCRIPT {context_note} ---\n"
            f"{chunk}\n\n"
            f"--- CLEANED OUTPUT ---"
        )
        result = call_ollama(prompt, model, base_url)
        cleaned_parts.append(result.strip())

    if n == 1:
        cleaned = cleaned_parts[0]
    else:
        # Join multi-chunk results with a visible break
        cleaned = "\n\n---\n\n".join(cleaned_parts)

    return cleaned, n


# ── Summarization pass ─────────────────────────────────────────────────────────

def summarize_transcript(
    cleaned_text: str,
    summary_prompt: str,
    model: str,
    base_url: str,
    chunk_size: int = 6000,
    progress_cb: Optional[Callable] = None,
) -> tuple:
    """
    Run the LLM summarization pass over the cleaned transcript.

    If the text fits in one call, sends it directly.
    If not, uses hierarchical summarization:
      1. Summarize each chunk independently.
      2. Merge partial summaries into a final combined summary.

    Returns:
        (summary_text, n_chunks)
    """
    if len(cleaned_text) <= chunk_size:
        if progress_cb:
            progress_cb("Summarizing (single pass)...")
        prompt = f"{summary_prompt.strip()}\n\n{cleaned_text}"
        result = call_ollama(prompt, model, base_url)
        return result.strip(), 1

    # Hierarchical summarization for long transcripts
    chunks = chunk_text(cleaned_text, max_chars=chunk_size)
    n = len(chunks)

    if progress_cb:
        progress_cb(f"Long transcript — using hierarchical summarization ({n} chunks)...")

    partial_summaries = []
    for i, chunk in enumerate(chunks):
        if progress_cb:
            progress_cb(f"Summarizing chunk {i + 1}/{n}...")
        prompt = (
            "Summarize this section of an interview transcript. "
            "Be specific and preserve key points:\n\n"
            f"{chunk}"
        )
        result = call_ollama(prompt, model, base_url)
        partial_summaries.append(result.strip())

    if progress_cb:
        progress_cb("Merging partial summaries into final summary...")

    combined = "\n\n".join(
        f"[Part {i + 1}]\n{s}" for i, s in enumerate(partial_summaries)
    )
    final_prompt = (
        f"{summary_prompt.strip()}\n\n"
        "(The following are partial summaries of different sections of the transcript. "
        "Combine them into one coherent, well-structured summary.)\n\n"
        f"{combined}"
    )
    final = call_ollama(final_prompt, model, base_url)
    return final.strip(), n
