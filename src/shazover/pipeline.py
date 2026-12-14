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

from . import asr, audio, llm, lyrics, search, separation
from .config import get_settings

log = logging.getLogger(__name__)

MIN_WORDS = 5

StatusCb = Callable[[str], None]


class Candidate(BaseModel):
    title: str
    artist: str = ""
    confidence: float = 0.0
    language: str | None = None
    source: str = ""  # "A" | "B" | "A-llm" | "B-hint"; merged candidates join them: "A+B"
    note: str = ""
    lyrics_match: float | None = None  # 0..1 fuzzy match of the transcripts against found lyrics
    lyrics_url: str | None = None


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
    judge_debug: dict = Field(default_factory=dict)  # per-candidate agreement / lyrics match / prior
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


def _merge(cands: list[Candidate]) -> list[Candidate]:
    """Fuzzy-merge candidates that are the same song; sources are joined ("A+B"), best confidence/title kept."""
    out: list[Candidate] = []
    for c in sorted(cands, key=lambda c: c.confidence, reverse=True):
        for m in out:
            if lyrics.same_song(m.title, m.artist, c.title, c.artist):
                srcs = m.source.split("+")
                for x in c.source.split("+"):
                    if x and x not in srcs:
                        srcs.append(x)
                m.source = "+".join(srcs)
                if not m.artist and c.artist:
                    m.artist = c.artist
                break
        else:
            out.append(c.model_copy())
    return out


# ---------------------------------------------------------------- branch A (lyrics)

PHRASES_PROMPT = """Below is a raw automatic transcription (Whisper, may contain errors) of the vocals of a song fragment.
The song may be a cover or a translated version. The recording started at a random point of the song (not from the beginning) and may be cut mid-word at both ends: ignore the first and last few words, prefer phrases from the middle.
Task: fix obvious ASR errors and choose 2-3 distinctive, searchable lyric phrases (4-8 words each, not generic like "I love you").
Also give the corrected text of the most legible part (up to ~25 words), and, if the language is not English, the same 2-3 phrases translated back into English as the original lyrics would most likely read.
Reply with ONLY JSON:
{{"language": "<language name in English>", "lyrics_word": "<the word for 'song lyrics' in that language>", "phrases": ["...", "..."], "corrected_text": "...", "english_phrases": ["..."]}}

Transcription (detected language: {lang}):
{text}"""

EXTRACT_PROMPT = """These are web search results for lyric phrases from a song fragment that may be a cover or a translation.
Identify which songs the phrases most likely come from. If a result page is about a cover or translation, prefer naming the ORIGINAL song and original artist (mention the cover in "note").
Only use songs that actually appear in the results. Reply with ONLY JSON:
{{"candidates": [{{"title": "...", "artist": "...", "confidence": 0.0-1.0, "note": "..."}}]}}  (max 3, best first; empty list if nothing fits)

Transcript: {text}

Search results:
{results}"""


RECOGNIZE_PROMPT = """Below is a raw automatic transcription (Whisper, may contain errors) of the vocals of a song fragment.
The song may be a cover or a translated version; the fragment starts and ends at random points. Using ONLY your own knowledge of songs, name the ORIGINAL songs these lyrics come from (up to 3). Do not invent songs: if you do not recognise the lyrics, return an empty list.
Reply with ONLY JSON:
{{"candidates": [{{"title": "...", "artist": "...", "confidence": 0.0-1.0, "note": "..."}}]}}

Transcription (detected language: {lang}):
{text}"""


async def _llm_recognize(tr: asr.Transcript) -> list[Candidate]:
    s = get_settings()
    try:
        r = await llm.chat_json(s.llm_text_model, [{"role": "user", "content": RECOGNIZE_PROMPT.format(
            lang=tr.language, text=tr.text)}])
    except Exception as e:
        log.warning("A-llm failed: %s", e)
        return []
    items = r.get("candidates") if isinstance(r, dict) else r
    # knowledge-only guesses are less reliable than search-backed ones
    cs = _candidates(items, "A-llm")
    for c in cs:
        c.confidence = min(c.confidence, 0.8)
    return cs


async def branch_a(prep: audio.PreparedAudio, workdir: Path, vocals_fut: asyncio.Future | None = None) -> BranchResult:
    s = get_settings()
    res = BranchResult(name="A")
    try:
        with timed("A.demucs"):
            vocals = await asyncio.to_thread(separation.extract_vocals, prep.clip_wav, workdir / "vocals.wav")
    except BaseException:
        if vocals_fut and not vocals_fut.done():
            vocals_fut.set_result(None)
        raise
    if vocals_fut and not vocals_fut.done():
        vocals_fut.set_result(vocals)
    with timed("A.whisper"):
        v16 = await asyncio.to_thread(audio.to_16k_mono, vocals, workdir / "vocals16k.wav")
        tr = await asyncio.to_thread(asr.transcribe, v16)
    res.transcript, res.language = tr.text, tr.language
    res.debug["vocals_words"] = tr.word_count
    if tr.dropped_words:
        res.debug["words_dropped"] = tr.dropped_words
    if tr.word_count < MIN_WORDS:
        res.debug["note"] = "too little text recognized in vocals"
        if s.a_llm and tr.word_count >= 2:  # a couple of words can still ring a bell for the LLM
            res.candidates = await _llm_recognize(tr)
        return res

    llm_task = asyncio.create_task(_llm_recognize(tr)) if s.a_llm else None
    with timed("A.phrases"):
        p = await llm.chat_json(s.llm_text_model, [{"role": "user", "content": PHRASES_PROMPT.format(
            lang=tr.language, text=tr.text)}])
    if not isinstance(p, dict):
        p = {}
    phrases = [x for x in (p.get("phrases") or []) if isinstance(x, str) and x.strip()][:3]
    lw = str(p.get("lyrics_word") or "").strip()
    res.debug["phrases"] = phrases
    en_phrases = [x for x in (p.get("english_phrases") or []) if isinstance(x, str) and x.strip()][:3]
    corrected = str(p.get("corrected_text") or "").strip()

    queries = [f'"{x}" lyrics' for x in phrases]
    if lw and lw.lower() != "lyrics" and phrases:
        queries.append(f'"{phrases[0]}" {lw}')
    if s.query_variants:
        queries += [f"{x} lyrics" for x in phrases[:2]]  # unquoted: survives one wrong ASR word
        if corrected:
            queries.append(" ".join(corrected.split()[:12]) + " lyrics")
        queries += [f'"{x}" lyrics' for x in en_phrases if x.lower() not in {q.lower() for q in phrases}][:2]
        res.debug["english_phrases"] = en_phrases
    queries = list(dict.fromkeys(queries))
    hit_lists: list = []
    if queries:
        with timed("A.search"):
            hit_lists = await asyncio.gather(*(search.search(q, 5) for q in queries))
    res.debug["queries"] = queries
    res.debug["search_hits"] = sum(len(h) for h in hit_lists)
    blocks = [f"Query: {q}\n{search.format_hits(h)}" for q, h in zip(queries, hit_lists)]

    cands: list[Candidate] = []
    if any(hit_lists):
        with timed("A.extract"):
            r = await llm.chat_json(s.llm_text_model, [{"role": "user", "content": EXTRACT_PROMPT.format(
                text=" ".join(phrases) or tr.text[:200], results="\n\n".join(blocks))}])
        cands = _candidates(r.get("candidates") if isinstance(r, dict) else r, "A")
    elif not llm_task:
        res.error = "search returned no results"
    if llm_task:
        with timed("A.llm_recognize"):
            try:
                known = await asyncio.wait_for(llm_task, 25)
            except asyncio.TimeoutError:
                known = []
                res.debug["a_llm"] = "timeout"
        res.debug["a_llm_candidates"] = len(known)
        cands = _merge(cands + known)
        if not cands and not any(hit_lists):
            res.error = "search returned no results"
    res.candidates = cands
    return res


# ---------------------------------------------------------------- branch B (audio LLM)

AUDIO_PROMPT = """Listen to this music fragment. It was recorded at a random point of a song that was already playing (do not assume it is the intro; the start and end may be cut mid-phrase; there may be background noise or speech). It may be a COVER (different artist, style, language or arrangement) of a well-known song, a live version or a translation.
Do the following:
1. Transcribe the lyrics you hear (original language, as accurately as you can; empty string if instrumental).
2. Identify the ORIGINAL song (not the cover): up to 3 candidates with your confidence 0.0-1.0. Do not invent songs: if you are unsure, give low confidence or fewer candidates.
Reply with ONLY JSON:
{"transcript": "...", "language": "<language>", "candidates": [{"title": "...", "artist": "...", "confidence": 0.0, "note": "..."}]}"""


HINT_PROMPT = AUDIO_PROMPT + """

Hint: an automatic transcription of the isolated vocals (may contain errors) is: "{hint}"
Use it as a hint for the words, but rely on what you hear; the melody and arrangement matter too."""


async def branch_b(prep: audio.PreparedAudio, workdir: Path | None = None,
                   vocals_fut: asyncio.Future | None = None) -> BranchResult:
    s = get_settings()
    res = BranchResult(name="B")
    files = [prep.clip_mp3]
    labels: list[str] = []
    prompt = AUDIO_PROMPT
    if s.b_stem and vocals_fut is not None and workdir is not None:
        try:
            vocals = await asyncio.wait_for(asyncio.shield(vocals_fut), s.branch_timeout_s / 2)
        except asyncio.TimeoutError:
            vocals = None
        if vocals:
            stem = await asyncio.to_thread(audio.encode_mp3, vocals, workdir / "vocals_b.mp3")
            files = [prep.clip_mp3, stem]
            labels = ["Audio 1: the full mix.", "Audio 2: the same fragment, isolated vocals (clearer words)."]
            prompt = AUDIO_PROMPT + "\nTwo audio files are attached: the full mix and the isolated vocals of the same fragment."
            res.debug["stem"] = True
        else:
            res.debug["stem"] = "unavailable, mix only"
    with timed("B.audio_llm"):
        r = await llm.chat_json(s.llm_audio_model, llm.audio_message(prompt, *files, labels=labels))
    if not isinstance(r, dict):
        raise ValueError("unexpected reply shape")
    res.transcript = str(r.get("transcript") or "")
    res.language = r.get("language")
    res.candidates = _candidates(r.get("candidates"), "B")
    return res


async def b_hint_pass(prep: audio.PreparedAudio, hint: str) -> list[Candidate]:
    """Second audio-LLM call given the Whisper transcript. Run after A so the branches stay independent."""
    s = get_settings()
    prompt = HINT_PROMPT.replace("{hint}", hint[:600].replace('"', "'"))
    r = await llm.chat_json(s.llm_audio_model, llm.audio_message(prompt, prep.clip_mp3))
    return _candidates(r.get("candidates") if isinstance(r, dict) else None, "B-hint")


# ---------------------------------------------------------------- judge

JUDGE_PROMPT = """You identify the ORIGINAL song behind a (possibly cover) music fragment.
Several independent methods produced candidates; web search results were gathered to verify each candidate.
Rules:
- Pick the candidate best supported by the evidence. Agreement of several methods (see "sources") is strong evidence.
- "lyrics_match" (0-1) is a computed fuzzy match of the transcripts against the real lyrics page found for that candidate: >0.5 is strong proof, <0.15 means the lyrics were not found or do not match (but covers/translations legitimately differ, and the page may be missing). "prior" is a computed score from agreement and lyrics_match: do not ignore it; deviate from it only for a clear reason that you state.
- Lyrics of a cover/translation may differ from the original; take that into account.
- Do not trust a candidate that no search result supports. If nothing is convincing, give low confidence.
- Always report the ORIGINAL song/artist, not the cover performer.
Reply with ONLY JSON:
{{"title": "...", "artist": "...", "confidence": 0.0-1.0, "reasoning": "1-3 sentences, in {answer_lang}", "is_cover_guess": true|false|null, "source_url": "url from the results supporting the answer or null", "alternatives": [{{"title": "...", "artist": "...", "confidence": 0.0}}]}}
(alternatives: up to 2 other plausible songs)

Method A (vocals -> Whisper -> lyrics search) transcript: {ta}
Method B (audio LLM) transcript: {tb}

Candidates (JSON, with computed signals):
{cands}

Verification search results:
{evidence}"""


def _key(c: Candidate) -> str:
    return re.sub(r"\W+", " ", f"{lyrics.norm_title(c.title)} {lyrics.norm_artist(c.artist)}").strip()


def _prior(c: Candidate) -> float:
    """Deterministic score from independent agreement and lyrics proof."""
    srcs = set(c.source.split("+"))
    base = c.confidence
    indep = {x.split("-")[0] for x in srcs}  # "A" and "A-llm" are not independent of each other
    if len(indep) >= 2:
        base = min(1.0, max(base, 0.5) + 0.2)
    if c.lyrics_match is not None:
        base = min(1.0, base + 0.4 * c.lyrics_match) if c.lyrics_match >= 0.3 else base * (0.85 if c.lyrics_match < 0.1 else 1.0)
    return round(base, 3)


async def _verify_candidate(c: Candidate, transcripts: list[str], lyrics_verify: bool
                            ) -> tuple[str, str, list[search.Hit]]:
    """Search for the candidate; with lyrics_verify also score the transcripts against fetched lyrics pages."""
    who = f'"{c.title}" "{c.artist}"' if c.artist else f'"{c.title}"'
    q = f"{who} lyrics"
    if not lyrics_verify:
        return q, "", await search.search(q, 4)
    hits = await search.search(q, 5, depth="advanced", domains=search.LYRICS_DOMAINS, raw=True)
    if not hits:  # no lyrics sites known to the engine for this song: ordinary search
        hits = await search.search(q, 4, raw=True)
    best, excerpt, url = 0.0, "", None
    for h in hits:
        text = h.raw or h.content
        for tr in transcripts:
            sc, ex = lyrics.lyrics_match(tr, text)
            if sc > best:
                best, excerpt, url = sc, ex, h.url
    if hits:
        c.lyrics_match = round(best, 3)
        c.lyrics_url = url
    return q, excerpt, hits


async def judge(a: BranchResult | None, b: BranchResult | None, answer_lang: str = "Russian") -> Result:
    s = get_settings()
    branches = [x for x in (a, b) if x is not None]
    top = sorted(_merge([c for br in branches for c in br.candidates]),
                 key=lambda c: (len(set(c.source.split("+"))), c.confidence), reverse=True)[:4]
    if not top:
        return Result(error="no candidates from either branch", branches=branches)

    transcripts = [br.transcript for br in branches if br.transcript.strip()]
    with timed("judge.search"):
        checks = await asyncio.gather(*(_verify_candidate(c, transcripts, s.lyrics_verify) for c in top))
    queries = [q for q, _, _ in checks]
    blocks = []
    for c, (q, excerpt, hits) in zip(top, checks):
        blk = f"Query: {q}\n{search.format_hits(hits)}"
        if excerpt:
            blk += f"\nBest matching lyrics excerpt ({c.lyrics_url}): {excerpt}"
        blocks.append(blk)
    for c in top:
        c.note = c.note[:120]
    cand_json = json.dumps([{"title": c.title, "artist": c.artist, "sources": c.source,
                             "method_confidence": c.confidence, "lyrics_match": c.lyrics_match,
                             "prior": _prior(c), "note": c.note} for c in top], ensure_ascii=False)

    prompt = JUDGE_PROMPT.format(
        answer_lang=answer_lang,
        ta=(a.transcript[:800] if a else "(branch failed)") or "(empty)",
        tb=(b.transcript[:800] if b else "(branch failed)") or "(empty)",
        cands=cand_json, evidence="\n\n".join(blocks))
    with timed("judge.llm"):
        r = await llm.chat_json(s.llm_judge_model or s.llm_text_model,
                                [{"role": "user", "content": prompt}], temperature=s.judge_temperature)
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
    result.judge_debug = {"candidates": [
        {"title": c.title, "artist": c.artist, "sources": c.source, "conf": c.confidence,
         "lyrics_match": c.lyrics_match, "lyrics_url": c.lyrics_url, "prior": _prior(c)} for c in top]}
    # deterministic floor: independent agreement + lyrics found must not be argued down below "confident"
    picked = next((c for c in top if lyrics.same_song(c.title, c.artist, result.title, result.artist)), None)
    if picked and picked.lyrics_match is not None and picked.lyrics_match >= 0.5 \
            and len({x.split("-")[0] for x in picked.source.split("+")}) >= 2 and result.confidence < 0.75:
        result.judge_debug["floored_from"] = result.confidence
        result.confidence = 0.75
    result.uncertain = result.confidence < s.low_confidence or not result.title
    if result.uncertain:  # top-3 = judge's pick + alternatives, topped up with raw candidates
        seen = {_key(Candidate(title=result.title, artist=result.artist))}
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
                        ("clip_demucs_input.wav", "clip.wav"), ("vocals_llm.mp3", "vocals_b.mp3")):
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
                "clip_s": s.clip_s if prep.clipped else round(prep.duration, 1), "window": prep.window}
        notify("listen")
        vocals_fut: asyncio.Future = asyncio.get_running_loop().create_future()
        a, b = await asyncio.gather(
            _guard("A", branch_a(prep, workdir, vocals_fut), s.branch_timeout_s),
            _guard("B", branch_b(prep, workdir, vocals_fut), s.branch_timeout_s))
        if s.b_hint and not b.error and a.transcript.strip():
            try:
                with timed("B.hint"):
                    hint_cands = await asyncio.wait_for(b_hint_pass(prep, a.transcript), s.branch_timeout_s)
                b.debug["hint_candidates"] = len(hint_cands)
                b.candidates = b.candidates + hint_cands
            except Exception as e:
                log.warning("B hint pass failed: %s", e)
                b.debug["hint_error"] = str(e)[:100]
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
