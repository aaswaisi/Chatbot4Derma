"""Chatbot4Derma v2: the Telegram bot.

A question is matched against the dermatology passages and answered by the
chat model from those passages, in the asker's language.
"""
import asyncio
import html
import logging
import os
import re
import sys

from telegram import Update
from telegram.error import BadRequest
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from . import config
from .lang import detect_lang
from .memory import RateLimiter, TopicMemory
from .reply import SLOW_DOWN, TEXT_ONLY, WAIT, WELCOME, render
from .smalltalk import smalltalk

log = logging.getLogger("derma.bot")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(WELCOME)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    question = update.message.text
    chat = (getattr(update.effective_chat, "id", None), getattr(update.effective_user, "id", None))
    if not smalltalk(question or ""):               # a greeting or thanks is answered at once and costs nothing
        if not context.bot_data["limiter"].allow(chat):
            log.info("kind=limited")
            await update.message.reply_text(SLOW_DOWN[detect_lang(question or "")])
            return
        await update.message.reply_text(WAIT)
    topics = context.bot_data["topics"]
    outcome = await asyncio.to_thread(context.bot_data["answerer"].answer, question, topics.get(chat))
    if outcome.kind == "answer":                    # what "and how is it treated?" will refer to;
        topics.set(chat, outcome.title)             # an answer with no article clears the earlier topic

    timings = " ".join(f"{k}={v}" for k, v in outcome.timings.items())
    log.info("kind=%s lang=%s gate=%s title=%r score=%.3f error=%s %s%s", outcome.kind, outcome.lang, outcome.gate,
             outcome.title, outcome.score, outcome.error, timings,
             f" text={question!r}" if config.LOG_TEXT else "")

    message = render(outcome, context.bot_data.get("show_source", True))
    try:
        await update.message.reply_text(message, parse_mode="HTML")
    except BadRequest:                              # Telegram refused the formatting: send it plain
        await update.message.reply_text(html.unescape(re.sub(r"</?b>", "", message)))


async def handle_other(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(TEXT_ONLY)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    log.error("update failed: %s", type(context.error).__name__)


def show_source() -> bool:
    """Whether replies use the paper bot's layout: title, category and answer label (SHOW_SOURCE=0 sends the answer alone)."""
    return os.environ.get("SHOW_SOURCE", "").strip().lower() not in ("0", "false", "no", "off")


def build_answerer(mode: str):
    """Load the search model and the index; in "llm" mode also set up the chat model."""
    from .answer import Answerer
    from .embedder import Embedder
    from .index import Retriever

    retriever = Retriever(Embedder(config.MODEL_DIR), config.CHROMA_PATH)
    llm = None
    if mode == "llm":
        from .llm import LLMClient
        llm = LLMClient(config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL,
                        extra_body=config.LLM_EXTRA_BODY, timeout=config.LLM_TIMEOUT)
    answerer = Answerer(retriever, llm, threshold=config.SCORE_THRESHOLD, rewrite=config.QUERY_REWRITE, mode=mode)
    retriever.search(["warm up"], 1)
    return answerer


def main() -> None:
    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    if not token:
        sys.exit("TELEGRAM_TOKEN is not set. Pass the bot token from @BotFather, "
                 "e.g. docker run --env-file .env chatbot4derma:v2")
    from .answer import MODES

    mode = os.environ.get("ANSWER_MODE", "").strip().lower() or "llm"
    if mode not in MODES:
        sys.exit(f"ANSWER_MODE must be one of {MODES}, not {mode!r}.")
    if mode == "llm" and not config.LLM_API_KEY:
        sys.exit("DEEPSEEK_API_KEY is not set (or LLM_API_KEY for another provider). "
                 "The bot needs it to write answers. ANSWER_MODE=excerpt runs without a model.")

    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)    # Telegram URLs contain the bot token

    answerer = build_answerer(mode)

    application = ApplicationBuilder().token(token).concurrent_updates(8).build()
    application.bot_data["answerer"] = answerer
    application.bot_data["show_source"] = show_source()
    application.bot_data["topics"] = TopicMemory(config.TOPIC_TTL_SECONDS)
    application.bot_data["limiter"] = RateLimiter(config.RATE_LIMIT_MESSAGES, config.RATE_LIMIT_SECONDS,
                                                  config.DAILY_LIMIT_PER_CHAT, config.DAILY_LIMIT_TOTAL)
    new_message = filters.UpdateType.MESSAGE & ~filters.COMMAND
    application.add_handler(CommandHandler(["start", "help"], start))
    application.add_handler(MessageHandler(new_message & filters.TEXT, handle_message))
    application.add_handler(MessageHandler(new_message & ~filters.TEXT & ~filters.StatusUpdate.ALL, handle_other))
    application.add_error_handler(on_error)

    log.info("bot is running: mode=%s model=%s threshold=%.2f rewrite=%s show_source=%s", mode,
             config.LLM_MODEL if mode == "llm" else "none", config.SCORE_THRESHOLD, config.QUERY_REWRITE,
             show_source())
    application.run_polling()


if __name__ == "__main__":
    main()
