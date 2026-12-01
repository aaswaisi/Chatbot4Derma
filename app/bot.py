"""Telegram bot: the notebook's handlers and messages, run as a long-lived service."""
import asyncio
import logging
import os
import sys

from telegram import Update
from telegram.error import BadRequest
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

from app.kb import get_collection, rag_query

logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
# httpx logs every request URL at INFO, and Telegram URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)


def build_response(results, bold="*"):
    response = ""
    for i in range(len(results["documents"][0])):
        title = results["metadatas"][0][i]["title"]
        cat = results["metadatas"][0][i]["category"]
        content = results["documents"][0][i][:1000] + "..."
        response += f"\n🩺 العنوان: {bold}{title}{bold}\n📚 التصنيف: {cat}\n\n📝 الإجابة: {content}\n\n"
    return response


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_query = update.message.text
    await update.message.reply_text("🔍  جاري تحليل استفسارك يرجى الانتظار ...")

    try:
        results = await asyncio.to_thread(rag_query, context.bot_data["collection"], user_query, 1)
        try:
            await update.message.reply_text(build_response(results), parse_mode="Markdown")
        except BadRequest as e:
            # An excerpt cut at 1,000 characters can leave a stray * that Telegram
            # refuses to parse (the Psoriasis article does). Send it unformatted
            # rather than answer with an error.
            if "parse entities" not in str(e).lower():
                raise
            await update.message.reply_text(build_response(results, bold=""))

    except Exception as e:
        await update.message.reply_text(f"Error : {str(e)}")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "مرحباً بك في روبوت الأمراض الجلدية! أرسل وصفاً أو سؤالاً عن الأعراض لتلقي تحليل طبي مبدئي."
    )


def main():
    token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    if not token:
        sys.exit(
            "TELEGRAM_TOKEN is not set. Pass the bot token from @BotFather, "
            "e.g. docker run -e TELEGRAM_TOKEN=... chatbot4derma"
        )

    collection = get_collection()
    rag_query(collection, "warm up", top_k=1)  # load the embedding model before the first message

    application = ApplicationBuilder().token(token).build()
    application.bot_data["collection"] = collection
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("🤖 Telegram bot is running. You can now send messages.")
    application.run_polling()


if __name__ == "__main__":
    main()
