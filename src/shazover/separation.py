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


def _separate(model, wav: torch.Tensor, device: str, shifts: int | None = None, overlap: float = 0.25) -> torch.Tensor:
    from demucs.apply import apply_model

    model.to(device)
    ref = wav.mean(0)
    norm = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        out = apply_model(model, norm[None], device=device, split=True, overlap=overlap,
                          shifts=get_settings().demucs_shifts if shifts is None else shifts, progress=False)[0]
    return out * (ref.std() + 1e-8) + ref.mean()


def _load_wav(path: Path, model) -> torch.Tensor:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != model.samplerate:
        raise ValueError(f"expected {model.samplerate} Hz input, got {sr}")
    wav = torch.from_numpy(np.ascontiguousarray(data.T))  # (channels, T)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    return wav


def _run_locked(model, wav: torch.Tensor, shifts: int | None = None, overlap: float = 0.25) -> torch.Tensor:
    """Separate with the global lock and MPS -> CPU fallback."""
    global _device
    with _lock:  # one demucs job at a time
        try:
            return _separate(model, wav, _device, shifts, overlap)
        except Exception as e:
            if _device == "cpu":
                raise
            log.warning("demucs failed on %s (%s); falling back to cpu", _device, e)
            _device = "cpu"
            return _separate(model, wav, "cpu", shifts, overlap)


def vocal_ratio(clip_wav: Path) -> float:
    """Blocking: cheap Demucs pass (no shifts, small overlap); RMS(vocals) / RMS(mix). Used to pick a window with singing."""
    model = load_model()
    wav = _load_wav(clip_wav, model)
    out = _run_locked(model, wav, shifts=0, overlap=0.1)
    voc = out[model.sources.index("vocals")]
    return float(voc.pow(2).mean().sqrt() / (wav.pow(2).mean().sqrt() + 1e-8))


def extract_vocals(clip_wav: Path, out_path: Path) -> Path:
    """Blocking: run demucs (two-stem vocals) on a 44.1k stereo wav. Call via asyncio.to_thread."""
    model = load_model()
    wav = _load_wav(clip_wav, model)
    out = _run_locked(model, wav)

    vocals = out[model.sources.index("vocals")]
    sf.write(str(out_path), vocals.cpu().numpy().T, model.samplerate, subtype="PCM_16")
    return out_path
