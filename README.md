# Shazover

PoC: send a cover (audio file / voice message / video note) to a Telegram bot and get the **original** song, confidence and reasoning.

Two independent branches produce candidates, an LLM judge verifies them via web search:
- **A (lyrics):** Demucs vocals -> faster-whisper -> LLM picks distinctive phrases -> Tavily search -> candidates
- **B (audio LLM):** clip -> multimodal model on OpenRouter (default `google/gemini-3.6-flash`) -> transcript + candidates
- **Judge:** verification search per candidate -> final JSON `{title, artist, confidence, reasoning, ...}`

## Setup (macOS, Apple Silicon)
```
brew install ffmpeg uv
uv sync
cp .env.example .env   # fill in keys
```
`.env`: `TELEGRAM_BOT_TOKEN` (from @BotFather), `OPENROUTER_API_KEY`, `TAVILY_API_KEY`,
`ALLOWED_USER_IDS` (comma-separated Telegram ids; send /id to the bot).

Demucs runs on MPS with CPU fallback (`PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically; set `DEMUCS_DEVICE=cpu` to force CPU).
First run downloads demucs/whisper weights (hundreds of MB).

## Run
```
uv run python -m shazover.cli sample.mp3     # pipeline without Telegram, prints branch details to stderr
uv run python -m shazover.bot                # Telegram bot (long polling); /id shows your Telegram ID; every answer is followed by a debug message
uv run python eval/run_eval.py               # accuracy per branch; fill eval/cases.csv first
```

Tracks > 90 s are cut to the loudest 60 s window (the recording usually starts mid-song). Telegram Bot API download limit is 20 MB.

## Listening to the processed audio
After each answer the bot sends the audio the models actually received (after denoise/normalization): `clip_llm.mp3` (branch B), `vocals_whisper.wav` (branch A, after Demucs), `clip_demucs_input.wav`.
The CLI keeps the same files in `tmp/artifacts/<id>/` and prints their paths. Tune `CLEAN_FILTER` / `VOCAL_FILTER` in `src/shazover/audio.py` or set `DENOISE=false`.
