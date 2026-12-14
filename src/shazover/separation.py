from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .config import get_settings

log = logging.getLogger(__name__)

_lock = threading.Lock()
_model = None
_device: str | None = None


def _pick_device() -> str:
    pref = get_settings().demucs_device
    if pref != "auto":
        return pref
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model():
    """Load htdemucs once (thread-safe)."""
    global _model, _device
    with _lock:
        if _model is None:
            from demucs.pretrained import get_model

            m = get_model(get_settings().demucs_model)
            m.eval()
            _device = _pick_device()
            _model = m
            log.info("demucs loaded (device=%s)", _device)
    return _model


def _separate(model, wav: torch.Tensor, device: str) -> torch.Tensor:
    from demucs.apply import apply_model

    model.to(device)
    ref = wav.mean(0)
    norm = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        out = apply_model(model, norm[None], device=device, split=True, overlap=0.25,
                          shifts=get_settings().demucs_shifts, progress=False)[0]
    return out * (ref.std() + 1e-8) + ref.mean()


def extract_vocals(clip_wav: Path, out_path: Path) -> Path:
    """Blocking: run demucs (two-stem vocals) on a 44.1k stereo wav. Call via asyncio.to_thread."""
    global _device
    model = load_model()
    data, sr = sf.read(str(clip_wav), dtype="float32", always_2d=True)
    if sr != model.samplerate:
        raise ValueError(f"expected {model.samplerate} Hz input, got {sr}")
    wav = torch.from_numpy(np.ascontiguousarray(data.T))  # (channels, T)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)

    with _lock:  # one demucs job at a time
        try:
            out = _separate(model, wav, _device)
        except Exception as e:
            if _device == "cpu":
                raise
            log.warning("demucs failed on %s (%s); falling back to cpu", _device, e)
            _device = "cpu"
            out = _separate(model, wav, "cpu")

    vocals = out[model.sources.index("vocals")]
    sf.write(str(out_path), vocals.cpu().numpy().T, model.samplerate, subtype="PCM_16")
    return out_path
