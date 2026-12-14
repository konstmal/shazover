from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from .config import get_settings

log = logging.getLogger(__name__)

_client: AsyncOpenAI | None = None


def client() -> AsyncOpenAI:
    global _client
    if _client is None:
        s = get_settings()
        _client = AsyncOpenAI(api_key=s.openrouter_api_key, base_url=s.openrouter_base_url, timeout=60)
    return _client


def parse_json(text: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences and surrounding prose."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON in reply")
    end = max(t.rfind("}"), t.rfind("]"))
    return json.loads(t[start : end + 1])


async def chat_json(model: str, messages: list[dict], *, temperature: float = 0.2, attempts: int = 2) -> Any:
    """Chat call expecting a JSON reply. Retries once on API error or invalid JSON."""
    last: Exception | None = None
    msgs = list(messages)
    for i in range(attempts):
        try:
            resp = await client().chat.completions.create(model=model, messages=msgs, temperature=temperature)
            content = resp.choices[0].message.content or ""
            return parse_json(content)
        except ValueError as e:  # invalid JSON (JSONDecodeError subclasses ValueError)
            last = e
            log.warning("invalid JSON from %s (attempt %d): %s", model, i + 1, e)
            msgs = msgs + [{"role": "user", "content": "Your reply was not valid JSON. Reply with ONLY a valid JSON object."}]
        except Exception as e:
            last = e
            log.warning("LLM call failed (%s, attempt %d): %s", model, i + 1, e)
            await asyncio.sleep(1)
    raise RuntimeError(f"LLM call failed: {last}")


def audio_message(prompt: str, *mp3s: Path, labels: list[str] | None = None) -> list[dict]:
    """One user message with the prompt and one or more mp3 clips (optionally preceded by a text label each)."""
    content: list[dict] = [{"type": "text", "text": prompt}]
    for i, mp3 in enumerate(mp3s):
        if labels and i < len(labels):
            content.append({"type": "text", "text": labels[i]})
        b64 = base64.b64encode(mp3.read_bytes()).decode()
        content.append({"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}})
    return [{"role": "user", "content": content}]
