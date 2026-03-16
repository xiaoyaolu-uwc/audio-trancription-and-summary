"""
Local audio transcription using faster-whisper.
faster-whisper is a reimplementation of OpenAI Whisper using CTranslate2,
which is significantly faster and has no extra build dependencies.
Install: pip install faster-whisper
"""


def transcribe(audio_path: str, model_name: str = "base") -> tuple:
    """
    Transcribe an audio file with faster-whisper.

    Returns:
        (raw_text, segments)
        - raw_text: full transcript as a single string
        - segments: list of {"start": float, "end": float, "text": str}

    Raises:
        ImportError if faster-whisper is not installed.
        RuntimeError on transcription failure.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ImportError(
            "faster-whisper is not installed.\n"
            "Fix: pip install faster-whisper"
        )

    # device="cpu", compute_type="int8" works on any machine without a GPU.
    # On Apple Silicon you can try device="cpu" with compute_type="int8" or "float32".
    model = WhisperModel(model_name, device="cpu", compute_type="int8")

    segments_iter, _info = model.transcribe(audio_path, beam_size=5)

    segments = []
    for seg in segments_iter:
        segments.append(
            {
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": seg.text.strip(),
            }
        )

    raw_text = "\n".join(s["text"] for s in segments)
    return raw_text, segments
