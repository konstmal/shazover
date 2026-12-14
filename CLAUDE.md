# Shazover

PoC: a Telegram bot that identifies the ORIGINAL song behind a cover. User sends audio (file / voice / video note), bot replies with `Title — Artist (confidence)`, reasoning, source link, then a debug message and the processed audio files.

Use case to keep in mind: the user records a random stretch of a song that is already playing (not from the start), possibly noisy and short; edges may be cut mid-phrase.

## Stack
Python 3.11+, uv, aiogram 3 (long polling), ffmpeg (system, `brew install ffmpeg`), demucs (htdemucs, MPS with CPU fallback), faster-whisper (CPU int8), `openai` SDK -> OpenRouter, `tavily-python`, pydantic / pydantic-settings. Runs locally on Apple Silicon Mac.

## Commands
```
uv sync
cp .env.example .env                          # fill in keys
uv run python -m shazover.cli file.mp3        # pipeline without Telegram; stderr = branch details, stdout = final JSON
uv run python -m shazover.bot                 # Telegram bot (or: uv run shazover)
uv run python eval/run_eval.py                # accuracy per branch; fill eval/cases.csv (audio in eval/audio/, gitignored)
```
No test suite yet; verify via CLI/eval. Never commit `.env`, `tmp/`, `.venv/`. `plans/` is gitignored.

## Config (.env, see `.env.example`, defined in `src/shazover/config.py`)
- Secrets: `TELEGRAM_BOT_TOKEN`, `OPENROUTER_API_KEY`, `TAVILY_API_KEY`; `ALLOWED_USER_IDS` (comma-separated, parsed with `NoDecode`).
- Models: `LLM_AUDIO_MODEL`, `LLM_TEXT_MODEL` (default `google/gemini-3.6-flash`; the old `gemini-2.5-flash` was removed from OpenRouter; audio model must support `audio` input), `WHISPER_MODEL` (small), `DEMUCS_MODEL` (htdemucs | htdemucs_ft), `DEMUCS_SHIFTS` (2), `DEMUCS_DEVICE` (auto|mps|cpu).
- `DENOISE` (true) toggles all ffmpeg cleanup filters.
- Tunables in Settings: `branch_timeout_s=150`, `max_file_mb=20`, `long_track_s=90`, `clip_s=60`, `concurrency=1`, `low_confidence=0.5`, `tmp_dir=tmp/`.
- `src/shazover/__init__.py` sets `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- torch/torchaudio pinned `>=2.5,<2.9` in pyproject (older torch + new torchaudio fails to load).

## Architecture (`src/shazover/`)
- `audio.py` - ffprobe/ffmpeg. `prepare()`: if duration > 90 s, cut the LOUDEST 60 s window (`loudest_window_start`, RMS per second) else use whole file; writes `clip.wav` (44.1k stereo, for Demucs) and `clip.mp3` (64k mono, for audio LLM). `to_16k_mono()` makes the Whisper input. Filters: `CLEAN_FILTER` (highpass + loudnorm, deliberately NO afftdn before Demucs - artifacts hurt separation), `VOCAL_FILTER` (highpass, gentle afftdn, dynaudnorm, alimiter) applied to the vocals stem. Tune these constants for sound quality.
- `separation.py` - Demucs two-source vocals extraction, model loaded once, lock, MPS -> CPU fallback on failure.
- `asr.py` - faster-whisper, language auto, `vad_filter=True`; returns `Transcript(text, language)`.
- `llm.py` - OpenRouter client, `chat_json` (1 retry on API error / invalid JSON), `audio_message` builds `input_audio` (base64 mp3) content.
- `search.py` - Tavily wrapper with 1 retry, returns `[]` on failure.
- `pipeline.py` - `identify(path, on_status)`:
  1. prepare audio (in `tmp/<uuid>/`, removed in `finally`)
  2. Branch A (lyrics): Demucs -> Whisper -> if < 5 words, no candidates -> LLM picks 2-3 phrases (ignores cut edges) -> Tavily -> LLM extracts candidates
  3. Branch B (audio LLM): mp3 -> transcript + up to 3 candidates (prompt says fragment is a random excerpt)
  4. A and B run in parallel via `_guard` (timeout 90 s, failures become `BranchResult.error`); both fail -> `Result.error`
  5. `judge`: verification Tavily search per top candidate -> LLM returns `{title, artist, confidence, reasoning, is_cover_guess, source_url, alternatives}`; confidence < 0.5 -> `uncertain` with top-3.
  Models: `Candidate`, `BranchResult` (with `debug` dict), `Result` (also `audio_info`, `judge_queries`, `artifacts`). Processed audio (`clip_llm.mp3`, `vocals_whisper.wav`, `clip_demucs_input.wav`) is copied to `tmp/artifacts/<id>/`; the caller deletes it (bot does; CLI keeps and prints paths).
  Heavy sync work goes through `asyncio.to_thread`. `warmup()` preloads Demucs/Whisper at bot start.
- `bot.py` - whitelist (`/id` works for everyone and shows the user's Telegram id; `/start` is for whitelisted users), accepts audio/voice/video_note/documents with audio/video mime or known extension, 20 MB limit, one job per user, global semaphore, status message edits (download -> listen -> search). After the answer: debug message(s) (audio handling, per-branch full transcript, language, debug fields, candidates, judge queries, final decision; split into 4000-char chunks), then the processed audio files as documents.
- `cli.py` - debug run without Telegram.
- `eval/run_eval.py`, `eval/cases.csv` - top-1 accuracy for A, B, any branch, final. Target of PoC: >= 60% on covers with vocals. `cases.csv` is still empty.

## Status / notes
- Local stages (ffmpeg, Demucs on MPS, Whisper) verified on synthetic audio. LLM/Tavily/Telegram flows were run by the user with real keys; accuracy on real covers has not been measured yet (eval cases not filled).
- Known risks: audio-LLM hallucinations (hence mandatory judge with search evidence), translated covers, loud-window selection can pick background noise, Demucs struggles with echoey phone recordings.
- Out of scope: embedding-based cover detection, YouTube links, deployment, DB.
- Possible follow-ups: vocal-energy-based window selection, `htdemucs_ft`, `EXTRACT_PROMPT` mention that the fragment is a random excerpt, tests.

## Conventions
- Communicate with the user in Russian; code, comments and identifiers in English.
- Don't commit unless asked; keep secrets out of git.
