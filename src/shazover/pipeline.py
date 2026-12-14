from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from . import asr, audio, llm, search, separation
from .config import get_settings

log = logging.getLogger(__name__)

MIN_WORDS = 5

StatusCb = Callable[[str], None]


class Candidate(BaseModel):
    title: str
    artist: str = ""
    confidence: float = 0.0
    language: str | None = None
    source: str = ""  # "A" | "B"
    note: str = ""


class BranchResult(BaseModel):
    name: str
    candidates: list[Candidate] = Field(default_factory=list)
    transcript: str = ""
    language: str | None = None
    error: str | None = None
    debug: dict = Field(default_factory=dict)


class Alternative(BaseModel):
    title: str
    artist: str = ""
    confidence: float = 0.0


class Result(BaseModel):
    title: str = ""
    artist: str = ""
    confidence: float = 0.0
    reasoning: str = ""
    is_cover_guess: bool | None = None
    source_url: str | None = None
    alternatives: list[Alternative] = Field(default_factory=list)
    uncertain: bool = False
    error: str | None = None
    audio_info: dict = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)  # label -> file path (processed audio actually sent to models)
    judge_queries: list[str] = Field(default_factory=list)
    branches: list[BranchResult] = Field(default_factory=list)


@contextmanager
def timed(stage: str):
    t = time.perf_counter()
    try:
        yield
    finally:
        log.info("stage %-22s %.1fs", stage, time.perf_counter() - t)


def _f(v, default=0.0) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return default


def _candidates(items, source: str) -> list[Candidate]:
    out: list[Candidate] = []
    for it in items or []:
        if not isinstance(it, dict) or not str(it.get("title", "")).strip():
            continue
        out.append(Candidate(
            title=str(it["title"]).strip(), artist=str(it.get("artist") or "").strip(),
            confidence=_f(it.get("confidence")), language=it.get("language"), source=source,
            note=str(it.get("note") or "")))
    out.sort(key=lambda c: c.confidence, reverse=True)
    return out[:3]


# ---------------------------------------------------------------- branch A (lyrics)

PHRASES_PROMPT = """Below is a raw automatic transcription (Whisper, may contain errors) of the vocals of a song fragment.
The song may be a cover or a translated version. The recording started at a random point of the song (not from the beginning) and may be cut mid-word at both ends: ignore the first and last few words, prefer phrases from the middle.
Task: fix obvious ASR errors and choose 2-3 distinctive, searchable lyric phrases (4-8 words each, not generic like "I love you").
Reply with ONLY JSON:
{{"language": "<language name in English>", "lyrics_word": "<the word for 'song lyrics' in that language>", "phrases": ["...", "..."]}}

Transcription (detected language: {lang}):
{text}"""

EXTRACT_PROMPT = """These are web search results for lyric phrases from a song fragment that may be a cover or a translation.
Identify which songs the phrases most likely come from. If a result page is about a cover or translation, prefer naming the ORIGINAL song and original artist (mention the cover in "note").
Only use songs that actually appear in the results. Reply with ONLY JSON:
{{"candidates": [{{"title": "...", "artist": "...", "confidence": 0.0-1.0, "note": "..."}}]}}  (max 3, best first; empty list if nothing fits)

Transcript: {text}

Search results:
{results}"""


async def branch_a(prep: audio.PreparedAudio, workdir: Path) -> BranchResult:
    s = get_settings()
    res = BranchResult(name="A")
    with timed("A.demucs"):
        vocals = await asyncio.to_thread(separation.extract_vocals, prep.clip_wav, workdir / "vocals.wav")
    with timed("A.whisper"):
        v16 = await asyncio.to_thread(audio.to_16k_mono, vocals, workdir / "vocals16k.wav")
        tr = await asyncio.to_thread(asr.transcribe, v16)
    res.transcript, res.language = tr.text, tr.language
    res.debug["vocals_words"] = tr.word_count
    if tr.word_count < MIN_WORDS:
        res.debug["note"] = "too little text recognized in vocals"
        return res

    with timed("A.phrases"):
        p = await llm.chat_json(s.llm_text_model, [{"role": "user", "content": PHRASES_PROMPT.format(
            lang=tr.language, text=tr.text)}])
    phrases = [x for x in (p.get("phrases") or []) if isinstance(x, str) and x.strip()][:3]
    lw = str(p.get("lyrics_word") or "").strip()
    res.debug["phrases"] = phrases
    if not phrases:
        return res

    queries = [f'"{x}" lyrics' for x in phrases]
    if lw and lw.lower() != "lyrics":
        queries.append(f'"{phrases[0]}" {lw}')
    with timed("A.search"):
        hit_lists = await asyncio.gather(*(search.search(q, 5) for q in queries))
    res.debug["queries"] = queries
    res.debug["search_hits"] = sum(len(h) for h in hit_lists)
    blocks = [f"Query: {q}\n{search.format_hits(h)}" for q, h in zip(queries, hit_lists)]
    if not any(hit_lists):
        res.error = "search returned no results"
        return res

    with timed("A.extract"):
        r = await llm.chat_json(s.llm_text_model, [{"role": "user", "content": EXTRACT_PROMPT.format(
            text=" ".join(phrases), results="\n\n".join(blocks))}])
    res.candidates = _candidates(r.get("candidates") if isinstance(r, dict) else r, "A")
    return res


# ---------------------------------------------------------------- branch B (audio LLM)

AUDIO_PROMPT = """Listen to this music fragment. It was recorded at a random point of a song that was already playing (do not assume it is the intro; the start and end may be cut mid-phrase; there may be background noise or speech). It may be a COVER (different artist, style, language or arrangement) of a well-known song, a live version or a translation.
Do the following:
1. Transcribe the lyrics you hear (original language, as accurately as you can; empty string if instrumental).
2. Identify the ORIGINAL song (not the cover): up to 3 candidates with your confidence 0.0-1.0. Do not invent songs: if you are unsure, give low confidence or fewer candidates.
Reply with ONLY JSON:
{"transcript": "...", "language": "<language>", "candidates": [{"title": "...", "artist": "...", "confidence": 0.0, "note": "..."}]}"""


async def branch_b(prep: audio.PreparedAudio) -> BranchResult:
    s = get_settings()
    res = BranchResult(name="B")
    with timed("B.audio_llm"):
        r = await llm.chat_json(s.llm_audio_model, llm.audio_message(AUDIO_PROMPT, prep.clip_mp3))
    if not isinstance(r, dict):
        raise ValueError("unexpected reply shape")
    res.transcript = str(r.get("transcript") or "")
    res.language = r.get("language")
    res.candidates = _candidates(r.get("candidates"), "B")
    return res


# ---------------------------------------------------------------- judge

JUDGE_PROMPT = """You identify the ORIGINAL song behind a (possibly cover) music fragment.
Two independent methods produced candidates; web search results were gathered to verify each candidate.
Rules:
- Pick the candidate best supported by the search evidence and transcripts. Candidates from both methods agreeing is strong evidence.
- Lyrics of a cover/translation may differ from the original; take that into account.
- Do not trust a candidate that no search result supports. If nothing is convincing, give low confidence.
- Always report the ORIGINAL song/artist, not the cover performer.
Reply with ONLY JSON:
{{"title": "...", "artist": "...", "confidence": 0.0-1.0, "reasoning": "1-3 sentences, in {answer_lang}", "is_cover_guess": true|false|null, "source_url": "url from the results supporting the answer or null", "alternatives": [{{"title": "...", "artist": "...", "confidence": 0.0}}]}}
(alternatives: up to 2 other plausible songs)

Method A (vocals -> Whisper -> lyrics search) transcript: {ta}
Method A candidates: {ca}

Method B (audio LLM) transcript: {tb}
Method B candidates: {cb}

Verification search results:
{evidence}"""


def _key(c: Candidate) -> str:
    return re.sub(r"\W+", " ", f"{c.title} {c.artist}".lower()).strip()


def _fmt_c(cs: list[Candidate]) -> str:
    return json.dumps([c.model_dump(include={"title", "artist", "confidence", "note"}) for c in cs],
                      ensure_ascii=False) if cs else "(none)"


async def judge(a: BranchResult | None, b: BranchResult | None, answer_lang: str = "Russian") -> Result:
    s = get_settings()
    branches = [x for x in (a, b) if x is not None]
    merged: dict[str, Candidate] = {}
    for br in branches:
        for c in br.candidates:
            merged.setdefault(_key(c), c)
    top = sorted(merged.values(), key=lambda c: c.confidence, reverse=True)[:4]
    if not top:
        return Result(error="no candidates from either branch", branches=branches)

    queries = [f'"{c.title}" "{c.artist}" lyrics' if c.artist else f'"{c.title}" lyrics' for c in top]
    with timed("judge.search"):
        hit_lists = await asyncio.gather(*(search.search(q, 4) for q in queries))
    judge_queries = queries
    evidence = "\n\n".join(f"Query: {q}\n{search.format_hits(h)}" for q, h in zip(queries, hit_lists))

    prompt = JUDGE_PROMPT.format(
        answer_lang=answer_lang,
        ta=(a.transcript[:800] if a else "(branch failed)") or "(empty)",
        ca=_fmt_c(a.candidates) if a else "(branch failed)",
        tb=(b.transcript[:800] if b else "(branch failed)") or "(empty)",
        cb=_fmt_c(b.candidates) if b else "(branch failed)",
        evidence=evidence)
    with timed("judge.llm"):
        r = await llm.chat_json(s.llm_text_model, [{"role": "user", "content": prompt}], temperature=0.1)
    if not isinstance(r, dict):
        raise ValueError("unexpected judge reply")
    alts = [Alternative(title=str(x.get("title", "")), artist=str(x.get("artist") or ""),
                        confidence=_f(x.get("confidence")))
            for x in (r.get("alternatives") or []) if isinstance(x, dict) and x.get("title")]
    result = Result(
        title=str(r.get("title") or ""), artist=str(r.get("artist") or ""),
        confidence=_f(r.get("confidence")), reasoning=str(r.get("reasoning") or ""),
        is_cover_guess=r.get("is_cover_guess") if isinstance(r.get("is_cover_guess"), bool) else None,
        source_url=r.get("source_url") or None, alternatives=alts, branches=branches,
        judge_queries=queries)
    result.uncertain = result.confidence < s.low_confidence or not result.title
    if result.uncertain:  # top-3 = judge's pick + alternatives, topped up with raw candidates
        seen = {re.sub(r"\W+", " ", f"{result.title} {result.artist}".lower())}
        for c in top:
            if _key(c) not in seen and len(result.alternatives) < 2:
                result.alternatives.append(Alternative(title=c.title, artist=c.artist, confidence=c.confidence))
                seen.add(_key(c))
    return result


# ---------------------------------------------------------------- orchestration

async def _guard(name: str, coro, timeout: float) -> BranchResult:
    try:
        return await asyncio.wait_for(coro, timeout)
    except asyncio.TimeoutError:
        log.warning("branch %s timed out after %.0fs", name, timeout)
        return BranchResult(name=name, error=f"timeout {timeout:.0f}s")
    except Exception as e:
        log.exception("branch %s failed", name)
        return BranchResult(name=name, error=f"{type(e).__name__}: {e}")


def _save_artifacts(workdir: Path, keep_dir: Path) -> dict[str, str]:
    """Copy the processed audio that models actually received, so it can be listened to."""
    out: dict[str, str] = {}
    for label, name in (("clip_llm.mp3", "clip.mp3"), ("vocals_whisper.wav", "vocals16k.wav"),
                        ("clip_demucs_input.wav", "clip.wav")):
        f = workdir / name
        if f.exists():
            keep_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, keep_dir / label)
            out[label] = str(keep_dir / label)
    return out


async def identify(src: Path, on_status: StatusCb | None = None) -> Result:
    return await _identify(src, get_settings().tmp_dir / uuid.uuid4().hex, on_status)


async def _identify(src: Path, workdir: Path, on_status: StatusCb | None) -> Result:
    """Run both branches in parallel, then the judge. Never raises on branch failures.
    Result.artifacts lists processed audio files (in tmp/artifacts/<id>/); the caller should delete them."""
    s = get_settings()
    keep = s.tmp_dir / "artifacts" / workdir.name
    t0 = time.perf_counter()
    notify = on_status or (lambda _m: None)
    try:
        with timed("prepare"):
            prep = await asyncio.to_thread(audio.prepare, src, workdir)
        info = {"duration_s": round(prep.duration, 1), "clipped": prep.clipped, "start_s": round(prep.start_s, 1),
                "clip_s": s.clip_s if prep.clipped else round(prep.duration, 1)}
        notify("listen")
        a, b = await asyncio.gather(
            _guard("A", branch_a(prep, workdir), s.branch_timeout_s),
            _guard("B", branch_b(prep), s.branch_timeout_s))
        arts = _save_artifacts(workdir, keep)
        for br in (a, b):
            log.info("branch %s: %d candidates, error=%s", br.name, len(br.candidates), br.error)
        if a.error and b.error:
            return Result(error=f"both branches failed (A: {a.error}; B: {b.error})", branches=[a, b], audio_info=info, artifacts=arts)
        notify("search")
        ok_a = a if not a.error else None
        ok_b = b if not b.error else None
        try:
            result = await judge(ok_a, ok_b)
        except Exception as e:
            log.exception("judge failed")
            return Result(error=f"judge failed: {e}", branches=[a, b], audio_info=info, artifacts=arts)
        result.audio_info = info
        result.artifacts = arts
        result.branches = [a, b]  # keep failed branches visible for /debug
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        log.info("total %.1fs", time.perf_counter() - t0)


def warmup() -> None:
    """Blocking: preload heavy models (demucs, whisper)."""
    separation.load_model()
    asr.load_model()
