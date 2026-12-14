from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import get_settings


class AudioError(Exception):
    """The input could not be decoded as audio."""


@dataclass
class PreparedAudio:
    clip_wav: Path  # 44.1k stereo, for demucs
    clip_mp3: Path  # 64 kbps mono, for the audio LLM
    duration: float  # duration of the original file, seconds
    clipped: bool


# Mild cleanup for music: cut rumble, FFT denoise (noise floor tracked adaptively), loudness normalize.
CLEAN_FILTER = "highpass=f=50,afftdn=nr=12:nf=-35:tn=1,loudnorm=I=-16:TP=-1.5:LRA=11"
# Vocals stem -> Whisper: speech band only, a bit stronger denoise.
VOCAL_FILTER = "highpass=f=80,lowpass=f=8000,afftdn=nr=15:nf=-35:tn=1,loudnorm=I=-16:TP=-1.5:LRA=11"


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


def prepare(src: Path, workdir: Path) -> PreparedAudio:
    """Normalize input: pick a clip (middle 60 s for long tracks), make WAV for demucs and mp3 for the LLM."""
    s = get_settings()
    workdir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(src)

    trim: list[str] = []
    clipped = duration > s.long_track_s
    if clipped:
        start = max(0.0, (duration - s.clip_s) / 2)
        trim = ["-ss", f"{start:.2f}", "-t", f"{s.clip_s:.2f}"]

    clip_wav = workdir / "clip.wav"
    _run(["ffmpeg", "-y", "-v", "error", *trim, "-i", str(src), "-vn", *_af(CLEAN_FILTER), "-ar", "44100", "-ac", "2",
          "-c:a", "pcm_s16le", str(clip_wav)])
    clip_mp3 = workdir / "clip.mp3"
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(clip_wav), "-ac", "1", "-c:a", "libmp3lame",
          "-b:a", "64k", str(clip_mp3)])
    return PreparedAudio(clip_wav, clip_mp3, duration, clipped)


def to_16k_mono(src: Path, dst: Path) -> Path:
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(src), *_af(VOCAL_FILTER), "-ar", "16000", "-ac", "1",
          "-c:a", "pcm_s16le", str(dst)])
    return dst
