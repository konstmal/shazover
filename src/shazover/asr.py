from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from .config import get_settings

log = logging.getLogger(__name__)

_lock = threading.Lock()
_model = None


@dataclass
class Transcript:
    text: str
    language: str | None

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def load_model():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel

            _model = WhisperModel(get_settings().whisper_model, device="cpu", compute_type="int8")
            log.info("whisper loaded (%s)", get_settings().whisper_model)
    return _model


def transcribe(wav_16k: Path) -> Transcript:
    """Blocking; call via asyncio.to_thread."""
    model = load_model()
    with _lock:
        segments, info = model.transcribe(str(wav_16k), language=None, vad_filter=True, beam_size=5)
        text = " ".join(seg.text.strip() for seg in segments).strip()
    return Transcript(text=text, language=info.language)
