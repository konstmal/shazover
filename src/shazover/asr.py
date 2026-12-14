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
    dropped_words: int = 0  # words removed by the edge/probability filter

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
    s = get_settings()
    model = load_model()
    kw: dict = {"language": None, "beam_size": 5, "vad_filter": s.whisper_vad}
    if s.whisper_robust:
        # singing: avoid hallucination loops, retry hard segments at higher temperature, keep sung words in VAD
        kw.update(condition_on_previous_text=False, temperature=[0.0, 0.2, 0.4])
        if s.whisper_vad:
            kw["vad_parameters"] = {"threshold": 0.3, "min_silence_duration_ms": 1000}
    if s.whisper_word_filter:
        kw["word_timestamps"] = True
    dropped = 0
    with _lock:  # the segments generator must be consumed while holding the lock
        segments, info = model.transcribe(str(wav_16k), **kw)
        if s.whisper_word_filter:
            parts: list[str] = []
            dur = info.duration
            edge = s.whisper_edge_s if dur >= 4 * s.whisper_edge_s else 0.0  # don't eat very short clips
            for seg in segments:
                if not seg.words:
                    parts.append(seg.text.strip())
                    continue
                for w in seg.words:
                    edge_cut = edge and (w.start < edge or w.end > dur - edge)
                    if edge_cut or w.probability < s.whisper_min_word_prob:
                        dropped += 1
                    else:
                        parts.append(w.word.strip())
            text = " ".join(p for p in parts if p).strip()
        else:
            text = " ".join(seg.text.strip() for seg in segments).strip()
    return Transcript(text=text, language=info.language, dropped_words=dropped)
