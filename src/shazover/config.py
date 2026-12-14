from __future__ import annotations

from functools import lru_cache
from typing import Annotated
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    telegram_bot_token: str = ""
    openrouter_api_key: str = ""
    tavily_api_key: str = ""
    # Comma-separated Telegram user ids, e.g. "123,456"
    allowed_user_ids: Annotated[list[int], NoDecode] = []

    llm_audio_model: str = "google/gemini-3.6-flash"
    llm_text_model: str = "google/gemini-3.6-flash"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    whisper_model: str = "small"
    # htdemucs | htdemucs_ft (fine-tuned, ~4x slower, cleaner vocals)
    demucs_model: str = "htdemucs"
    # random-shift averaging: each +1 costs one more pass but gives cleaner vocals
    demucs_shifts: int = 2
    # "auto" -> mps if available else cpu
    demucs_device: str = "auto"

    tmp_dir: Path = ROOT / "tmp"
    branch_timeout_s: float = 90.0
    max_file_mb: int = 20
    long_track_s: float = 90.0
    clip_s: float = 60.0
    denoise: bool = True
    concurrency: int = 1
    low_confidence: float = 0.5

    @field_validator("allowed_user_ids", mode="before")
    @classmethod
    def _parse_ids(cls, v):
        if v is None or v == "":
            return []
        if isinstance(v, str):
            return [int(x) for x in v.replace(";", ",").split(",") if x.strip()]
        if isinstance(v, int):
            return [v]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
