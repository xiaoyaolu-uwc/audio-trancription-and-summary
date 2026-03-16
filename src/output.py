"""
Output file management.
All outputs for a pipeline run are saved to outputs/YYYYMMDD_HHMMSS/.
"""

import json
import re
from datetime import datetime
from pathlib import Path


def to_plain_text(markdown: str) -> str:
    """
    Convert basic markdown to readable plain text.
    Strips headers, bold/italic markers, inline code, and horizontal rules.
    """
    text = markdown
    # Remove ATX headers (# Heading → Heading)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic (**text**, *text*, __text__, _text_)
    text = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"_{1,3}(.+?)_{1,3}", r"\1", text, flags=re.DOTALL)
    # Remove inline code
    text = re.sub(r"`(.+?)`", r"\1", text)
    # Simplify horizontal rules
    text = re.sub(r"^[-*_]{3,}\s*$", "---", text, flags=re.MULTILINE)
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def save_outputs(
    output_base: str,
    raw_transcript: str,
    cleaned_transcript: str,
    summary: str,
    metadata: dict,
) -> str:
    """
    Save all pipeline outputs to a timestamped subdirectory.

    Files created:
      raw_transcript.txt        — raw Whisper output
      cleaned_transcript.md     — LLM-cleaned transcript (markdown)
      cleaned_transcript.txt    — plain-text version of above
      summary.md                — LLM summary (markdown)
      summary.txt               — plain-text version of above
      metadata.json             — run metadata (models, timing, chunking)

    Returns the path to the output directory as a string.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_base) / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "raw_transcript.txt").write_text(raw_transcript, encoding="utf-8")
    (out_dir / "cleaned_transcript.md").write_text(cleaned_transcript, encoding="utf-8")
    (out_dir / "cleaned_transcript.txt").write_text(
        to_plain_text(cleaned_transcript), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    (out_dir / "summary.txt").write_text(to_plain_text(summary), encoding="utf-8")
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return str(out_dir)
