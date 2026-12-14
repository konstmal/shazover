from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import get_settings


class AudioError(Exception):
    """The input could not be decoded as audio."""


@dataclass
class PreparedAudio:
    clip_wav: Path  # 44.1k stereo, for demucs
    clip_mp3: Path  # 64 kbps mono, for the audio LLM
    duration: float  # duration of the original file, seconds
    clipped: bool
    start_s: float = 0.0
    window: dict = field(default_factory=dict)  # how the clip window was chosen (debug)


# Before Demucs: no spectral denoise (its artifacts confuse the separator and smear vocals), only rumble cut + loudness.
CLEAN_FILTER = "highpass=f=50,loudnorm=I=-16:TP=-1.5:LRA=11"
# Vocals stem -> Whisper: Demucs already removed most noise; keep it gentle. dynaudnorm lifts quiet words.
VOCAL_FILTER = "highpass=f=80,afftdn=nr=6:nf=-40,dynaudnorm=f=150:g=15,alimiter=limit=0.95"


def _af(f: str) -> list[str]:
    return ["-af", f] if get_settings().denoise else []


def _run(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise AudioError(f"{cmd[0]} not found; install ffmpeg (brew install ffmpeg)") from e
    if p.returncode != 0:
        raise AudioError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "ffmpeg failed")
    return p.stdout


def probe_duration(src: Path) -> float:
    out = _run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)]
    ).strip()
    try:
        d = float(out)
    except ValueError as e:
        raise AudioError("not an audio file") from e
    if d <= 0:
        raise AudioError("empty audio")
    return d


def _rms_per_second(src: Path) -> np.ndarray:
    try:
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "8000",
                            "-f", "s16le", "-"], capture_output=True)
        x = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        x = np.zeros(0, dtype=np.float32)
    n = len(x) // 8000
    if n < 2:
        return np.zeros(0, dtype=np.float32)
    return np.sqrt((x[: n * 8000].reshape(n, 8000) ** 2).mean(axis=1))  # RMS per second


def loudest_window_start(src: Path, duration: float, window_s: float) -> float:
    """Start (s) of the window_s-long span with the most sound energy.

    The user usually records an arbitrary stretch of a song that is already playing, with silence/talking
    around it, so the loudest span is a better pick than the middle of the file."""
    e = _rms_per_second(src)
    n = len(e)
    if n < 2:
        return max(0.0, (duration - window_s) / 2)
    w = max(1, min(n, int(round(window_s))))
    sums = np.convolve(e, np.ones(w), mode="valid")
    # prefer the earliest window among near-equal ones (>=98% of the best) to avoid drifting to a random spot
    best = int(np.argmax(sums >= sums.max() * 0.98))
    return float(min(best, max(0.0, duration - window_s)))


def loud_window_candidates(src: Path, duration: float, window_s: float, k: int) -> list[float]:
    """Starts (s) of up to k non-overlapping loud windows (>= 60% of the best energy), loudest first."""
    e = _rms_per_second(src)
    n = len(e)
    if n < 2:
        return [max(0.0, (duration - window_s) / 2)]
    w = max(1, min(n, int(round(window_s))))
    sums = np.convolve(e, np.ones(w), mode="valid").astype(np.float64)
    floor = sums.max() * 0.6
    out: list[float] = []
    while len(out) < k and sums.max() >= floor and sums.max() > 0:
        i = int(np.argmax(sums))
        out.append(float(min(i, max(0.0, duration - window_s))))
        sums[max(0, i - w + 1): i + w] = 0  # forbid overlapping windows
    return out


def _vocal_window_start(src: Path, duration: float, workdir: Path) -> tuple[float, dict]:
    """Pick, among the loudest windows, the one with the largest vocal share (cheap Demucs pass).
    Falls back to the loudest window when nothing sounds like singing."""
    from . import separation

    s = get_settings()
    cands = loud_window_candidates(src, duration, s.clip_s, s.vocal_window_candidates)
    loud = loudest_window_start(src, duration, s.clip_s)
    scored: list[tuple[float, float]] = []
    for i, start in enumerate(cands):
        probe = workdir / f"probe{i}.wav"
        try:
            _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.2f}", "-t", f"{s.clip_s:.2f}", "-i", str(src),
                  "-vn", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(probe)])
            scored.append((start, separation.vocal_ratio(probe)))
        except Exception:
            continue
        finally:
            probe.unlink(missing_ok=True)
    info = {"method": "loudest", "candidates": [(round(a, 1), round(b, 3)) for a, b in scored]}
    if scored:
        start, ratio = max(scored, key=lambda t: t[1])
        if ratio >= 0.05:  # below that there is practically no vocal stem
            info["method"] = "vocal"
            return start, info
    return loud, info


def prepare(src: Path, workdir: Path) -> PreparedAudio:
    """Normalize input: pick a clip (middle 60 s for long tracks), make WAV for demucs and mp3 for the LLM."""
    s = get_settings()
    workdir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(src)

    trim: list[str] = []
    start = 0.0
    window: dict = {}
    clipped = duration > s.long_track_s
    if clipped:
        if s.vocal_window:
            start, window = _vocal_window_start(src, duration, workdir)
        else:
            start = loudest_window_start(src, duration, s.clip_s)
            window = {"method": "loudest"}
        trim = ["-ss", f"{start:.2f}", "-t", f"{s.clip_s:.2f}"]

    clip_wav = workdir / "clip.wav"
    _run(["ffmpeg", "-y", "-v", "error", *trim, "-i", str(src), "-vn", *_af(CLEAN_FILTER), "-ar", "44100", "-ac", "2",
          "-c:a", "pcm_s16le", str(clip_wav)])
    clip_mp3 = workdir / "clip.mp3"
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(clip_wav), "-ac", "1", "-c:a", "libmp3lame",
          "-b:a", "64k", str(clip_mp3)])
    return PreparedAudio(clip_wav, clip_mp3, duration, clipped, start, window)


def encode_mp3(src: Path, dst: Path, bitrate: str = "128k") -> Path:
    """Mono mp3 for the audio LLM (no extra filtering: used for the vocal stem, which is already clean)."""
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "1", "-c:a", "libmp3lame", "-b:a", bitrate, str(dst)])
    return dst


def to_16k_mono(src: Path, dst: Path) -> Path:
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(src), *_af(VOCAL_FILTER), "-ar", "16000", "-ac", "1",
          "-c:a", "pcm_s16le", str(dst)])
    return dst
