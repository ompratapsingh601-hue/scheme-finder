"""Telegram bot with text + voice-note support.

Setup:
  1. Talk to @BotFather on Telegram -> /newbot -> copy the token
  2. Put TELEGRAM_BOT_TOKEN=... in .env
  3. pip install "python-telegram-bot>=21" (and faster-whisper for voice)
  4. python bot_telegram.py
"""
from __future__ import annotations

import logging
import tempfile

from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from scheme_finder import Profile, SchemeFinder
from scheme_finder import config

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger("bot")

finder = SchemeFinder()
_whisper = None  # loaded lazily on the first voice note

WELCOME = (
    "🙏 नमस्ते! मैं *योजना मित्र* हूँ।\n"
    "अपने बारे में बताइए (राज्य, काम, उम्र) और मैं बताऊँगा कि कौन सी सरकारी योजनाएँ आपके काम की हैं।\n"
    "आप बोलकर (voice note) भी पूछ सकते हैं।\n\n"
    "Hi! I'm *Yojana Mitra*. Tell me your state, work and age, and I'll find government schemes for you. "
    "You can also send a voice note.\n\n"
    "/reset - start over · फिर से शुरू करें"
)


def _get_whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel  # optional dependency
        _whisper = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8")
    return _whisper


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data["profile"] = Profile().to_dict()
    await update.message.reply_text(WELCOME, parse_mode=ParseMode.MARKDOWN)


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data["profile"] = Profile().to_dict()
    await update.message.reply_text("✅ जानकारी हटा दी गई। Profile cleared - ask again!")


async def _answer(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> None:
    profile = Profile.from_dict(context.user_data.get("profile"))
    reply = finder.ask(text, profile)
    context.user_data["profile"] = reply.profile.to_dict()  # memory for follow-up answers
    # Telegram messages are limited to 4096 characters.
    for start_idx in range(0, len(reply.answer), 4000):
        await update.message.reply_text(reply.answer[start_idx:start_idx + 4000],
                                        disable_web_page_preview=True)


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.chat.send_action("typing")
    await _answer(update, context, update.message.text)


async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    try:
        model = _get_whisper()
    except ImportError:
        await update.message.reply_text("🎤 Voice is not enabled on this server. Please type your question.")
        return
    await update.message.chat.send_action("typing")
    voice_file = await update.message.voice.get_file()
    with tempfile.NamedTemporaryFile(suffix=".ogg") as tmp:
        await voice_file.download_to_drive(tmp.name)
        segments, info = model.transcribe(tmp.name, task="transcribe")
        text = " ".join(seg.text for seg in segments).strip()
    if not text:
        await update.message.reply_text("माफ़ कीजिए, आवाज़ समझ नहीं आई। Sorry, I couldn't understand the audio.")
        return
    await update.message.reply_text(f"🎤 आपने कहा / You said: “{text}”")
    await _answer(update, context, text)


def main() -> None:
    if not config.TELEGRAM_BOT_TOKEN:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN in your .env file (get one from @BotFather).")
    app = Application.builder().token(config.TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(MessageHandler(filters.VOICE, on_voice))
    log.info("Bot running (embedder=%s, llm=%s). Press Ctrl+C to stop.", finder.embedder.name, finder.llm.name)
    app.run_polling()


if __name__ == "__main__":
    main()
