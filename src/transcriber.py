"""
Local audio transcription using faster-whisper.
faster-whisper is a reimplementation of OpenAI Whisper using CTranslate2,
which is significantly faster and has no extra build dependencies.
Install: pip install faster-whisper
"""


def load_model(model_name: str):
    """
    Load and return a WhisperModel instance.
    Call this via a @st.cache_resource wrapper in app.py so the model
    is loaded once and reused across pipeline runs.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ImportError(
            "faster-whisper is not installed.\n"
            "Fix: pip install faster-whisper"
        )
    return WhisperModel(model_name, device="cpu", compute_type="int8")


def transcribe(audio_path: str, model_name: str = "base", model=None) -> tuple:
    """
    Transcribe an audio file with faster-whisper.

    Pass a pre-loaded model via the `model` parameter to avoid reloading
    on every run (use load_model() + @st.cache_resource in app.py).

    Returns:
        (raw_text, segments)
        - raw_text: full transcript as a single string
        - segments: list of {"start": float, "end": float, "text": str}
    """
    if model is None:
        model = load_model(model_name)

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
