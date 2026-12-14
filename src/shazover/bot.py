from __future__ import annotations

import asyncio
import html
import logging
import shutil
import sys
import uuid
from pathlib import Path

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command
from aiogram.types import FSInputFile, Message

from . import audio, pipeline
from .config import get_settings

log = logging.getLogger("shazover.bot")

router = Router()
_sem: asyncio.Semaphore
_busy: set[int] = set()

AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".oga", ".opus", ".flac", ".wma", ".mp4", ".mov", ".webm", ".mkv", ".amr"}


def allowed(msg: Message) -> bool:
    return bool(msg.from_user and msg.from_user.id in get_settings().allowed_user_ids)


@router.message(Command("start"))
async def cmd_start(msg: Message) -> None:
    if not allowed(msg):
        uid = msg.from_user.id if msg.from_user else "?"
        await msg.answer(f"Доступ закрыт. Ваш id: <code>{uid}</code>")
        return
    await msg.answer(
        "Пришли аудиофайл, голосовое или кружок с кавером — найду оригинал.\n"
        "/id — узнать свой Telegram ID")


@router.message(Command("id"))
async def cmd_id(msg: Message) -> None:
    uid = msg.from_user.id if msg.from_user else "?"
    await msg.answer(f"Ваш Telegram ID: <code>{uid}</code>")


def _media(msg: Message):
    """Return (file_id, file_size, suffix) for supported attachments, else None."""
    if msg.audio:
        a = msg.audio
        return a.file_id, a.file_size, Path(a.file_name or "").suffix or ".mp3"
    if msg.voice:
        return msg.voice.file_id, msg.voice.file_size, ".ogg"
    if msg.video_note:
        return msg.video_note.file_id, msg.video_note.file_size, ".mp4"
    if msg.document:
        d = msg.document
        suffix = Path(d.file_name or "").suffix.lower()
        if (d.mime_type or "").startswith(("audio/", "video/")) or suffix in AUDIO_EXT:
            return d.file_id, d.file_size, suffix or ".bin"
    return None


def format_debug(r: pipeline.Result) -> str:
    e = html.escape
    ai = r.audio_info
    out = ['<b>🛠 Debug</b>']
    if ai:
        out.append(f"Аудио: {ai.get('duration_s')} с; " + (f"вырезан самый громкий фрагмент {ai.get('clip_s')} с (начиная с {ai.get('start_s')} с)" if ai.get('clipped') else "использовано целиком")
                   + " → WAV 44.1k (Demucs) и mp3 64k mono (аудио-LLM)")
    for br in r.branches:
        if br.name == 'A':
            out.append("\n<b>Ветка A</b>: Demucs → вокал → Whisper → фразы → поиск")
        else:
            out.append("\n<b>Ветка B</b>: аудио-LLM")
        out.append(f"язык: {e(str(br.language))}; ошибка: {e(str(br.error))}")
        if br.transcript:
            who = "Whisper" if br.name == "A" else "аудио-LLM"
            out.append(f"📝 распознанный текст ({who}):\n<i>{e(br.transcript)}</i>")
        elif br.name == "A":
            out.append("📝 распознанный текст (Whisper): пусто")
        for k, v in br.debug.items():
            out.append(f"{e(k)}: {e(str(v))[:300]}")
        for c in br.candidates:
            out.append(f"• {e(c.title)} — {e(c.artist)} ({c.confidence:.2f}) {e(c.note[:80])}")
        if not br.candidates:
            out.append("кандидатов нет")
    if r.judge_debug.get("candidates"):
        out.append("\n<b>Сигналы судьи</b>:")
        for c in r.judge_debug["candidates"]:
            out.append(f"• {e(c['title'])} — {e(c['artist'])} [{e(c['sources'])}] conf={c['conf']:.2f} "
                       f"lyrics={c['lyrics_match']} prior={c['prior']}")
    if r.judge_queries:
        out.append("\n<b>Судья</b>: проверочные поиски: " + e('; '.join(r.judge_queries)))
    out.append(f"Решение: {e(r.title or '—')} — {e(r.artist)} ({r.confidence:.2f}), uncertain={r.uncertain}, cover={r.is_cover_guess}")
    if r.error:
        out.append(f"Ошибка: {e(r.error)}")
    return '\n'.join(out)


def format_result(r: pipeline.Result, debug: bool = False) -> str:
    e = html.escape
    if r.error:
        text = f"😕 Не удалось распознать.\n<i>{e(r.error)}</i>" if debug else "😕 Не удалось распознать эту песню."
    elif r.uncertain:
        lines = ["🤔 Не уверен. Лучшие варианты:"]
        first = [pipeline.Alternative(title=r.title, artist=r.artist, confidence=r.confidence)] if r.title else []
        for i, a in enumerate((first + r.alternatives)[:3], 1):
            lines.append(f"{i}. {e(a.title)} — {e(a.artist)} ({a.confidence:.0%})")
        if r.reasoning:
            lines.append(f"\n{e(r.reasoning)}")
        text = "\n".join(lines)
    else:
        text = f"🎵 <b>{e(r.title)} — {e(r.artist)}</b> ({r.confidence:.0%})"
        if r.is_cover_guess:
            text += "\nПохоже на кавер/версию — это оригинал."
        if r.reasoning:
            text += f"\n\n{e(r.reasoning)}"
        if r.source_url:
            text += f"\n\n{e(r.source_url)}"
    return text[:4000]


@router.message(F.audio | F.voice | F.video_note | F.document)
async def on_media(msg: Message, bot: Bot) -> None:
    if not allowed(msg):
        await msg.answer("Доступ закрыт.")
        return
    media = _media(msg)
    if media is None:
        await msg.answer("Это не похоже на аудио. Пришли аудиофайл, голосовое или кружок.")
        return
    file_id, size, suffix = media
    s = get_settings()
    if size and size > s.max_file_mb * 1024 * 1024:
        await msg.answer(f"Файл больше {s.max_file_mb} МБ — это лимит Telegram Bot API. Пришли фрагмент покороче.")
        return
    uid = msg.from_user.id
    if uid in _busy:
        await msg.answer("Я ещё обрабатываю твой предыдущий трек, подожди.")
        return
    _busy.add(uid)
    status = await msg.answer("⏳ в очереди…" if _sem.locked() else "📥 скачиваю…")
    dest = s.tmp_dir / f"dl_{uuid.uuid4().hex}{suffix}"
    try:
        async with _sem:
            s.tmp_dir.mkdir(parents=True, exist_ok=True)
            await bot.download(file_id, destination=dest)
            await status.edit_text("🎧 слушаю…")
            loop = asyncio.get_running_loop()

            def on_status(kind: str) -> None:
                text = "🔎 ищу…" if kind == "search" else "🎧 слушаю…"
                asyncio.run_coroutine_threadsafe(_safe_edit(status, text), loop)

            try:
                result = await pipeline.identify(dest, on_status)
            except audio.AudioError as e:
                await status.edit_text("Не получилось прочитать аудио. Проверь, что файл не повреждён.")
                log.warning("audio error: %s", e)
                return
            await status.edit_text(format_result(result), disable_web_page_preview=True)
            dbg = format_debug(result)
            for i in range(0, len(dbg), 4000):
                await msg.answer(dbg[i:i + 4000], disable_web_page_preview=True)
            await _send_artifacts(msg, result)
    except Exception:
        log.exception("handler failed")
        await _safe_edit(status, "⚠️ Что-то пошло не так, попробуй ещё раз.")
    finally:
        _busy.discard(uid)
        dest.unlink(missing_ok=True)


ARTIFACT_CAPTIONS = {
    "clip_llm.mp3": "Что услышала аудио-LLM (ветка B): после очистки, mp3 64k mono",
    "vocals_whisper.wav": "Что услышал Whisper (ветка A): вокал после Demucs и очистки, 16k mono",
    "vocals_llm.mp3": "Вокальный стем, отправленный аудио-LLM (ветка B, B_STEM=true)",
    "clip_demucs_input.wav": "Вход Demucs: очищенный клип 44.1k",
}


async def _send_artifacts(msg: Message, result: pipeline.Result) -> None:
    try:
        for label, path in result.artifacts.items():
            try:
                await msg.answer_document(FSInputFile(path, filename=label), caption=ARTIFACT_CAPTIONS.get(label, label))
            except Exception:
                log.exception("failed to send artifact %s", label)
    finally:
        if result.artifacts:
            shutil.rmtree(Path(next(iter(result.artifacts.values()))).parent, ignore_errors=True)


async def _safe_edit(message: Message, text: str) -> None:
    try:
        await message.edit_text(text)
    except Exception:
        pass


async def run() -> None:
    global _sem
    s = get_settings()
    if not s.telegram_bot_token:
        sys.exit("TELEGRAM_BOT_TOKEN is not set (see .env.example)")
    if not s.allowed_user_ids:
        log.warning("ALLOWED_USER_IDS is empty: nobody will be able to use the bot")
    _sem = asyncio.Semaphore(s.concurrency)
    log.info("warming up models (first run downloads demucs/whisper weights)…")
    await asyncio.to_thread(pipeline.warmup)
    bot = Bot(s.telegram_bot_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.include_router(router)
    log.info("bot started")
    await dp.start_polling(bot)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(run())


if __name__ == "__main__":
    main()
