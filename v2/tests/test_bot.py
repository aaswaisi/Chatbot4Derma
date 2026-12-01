import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest

from derma import bot, config
from derma.answer import Outcome
from derma.memory import RateLimiter, TopicMemory
from derma.reply import APOLOGY, SLOW_DOWN, TEXT_ONLY, THANKS, WAIT, WELCOME, render

ANSWER = Outcome("answer", "en", answer="Acne may be the cause of <these> spots.", title="Acne",
                 category="Follicular disorder", score=0.91, timings={"retrieve_ms": 12, "llm_ms": 900})


def make_update(text="What is acne?", side_effect=None, chat=7):
    message = SimpleNamespace(text=text, reply_text=AsyncMock(side_effect=side_effect))
    return SimpleNamespace(message=message, effective_message=message,
                           effective_chat=SimpleNamespace(id=chat), effective_user=SimpleNamespace(id=9))


def make_context(outcome=ANSWER, limiter=None):
    seen, topics_seen = [], []

    def answer(question, topic=""):
        seen.append(question)
        topics_seen.append(topic)
        return outcome
    bot_data = {"answerer": SimpleNamespace(answer=answer), "topics": TopicMemory(),
                "limiter": limiter if limiter is not None else RateLimiter(0, 60, 0, 0)}    # an empty one is falsy
    return SimpleNamespace(bot_data=bot_data, error=None, seen=seen, topics_seen=topics_seen)


def test_text_message_gets_wait_then_html_answer():
    update, context = make_update(), make_context()
    asyncio.run(bot.handle_message(update, context))
    calls = update.message.reply_text.await_args_list
    assert len(calls) == 2 and calls[0].args[0] == WAIT
    assert calls[1].args[0] == render(ANSWER) and calls[1].kwargs["parse_mode"] == "HTML"
    assert context.seen == ["What is acne?"]


def test_error_outcome_sends_apology():
    update = make_update()
    asyncio.run(bot.handle_message(update, make_context(Outcome("error", "en", error="http 402"))))
    assert update.message.reply_text.await_args_list[1].args[0] == APOLOGY["en"]


def test_bad_request_falls_back_to_plain_text():
    update = make_update(side_effect=[None, BadRequest("Can't parse entities"), None])
    asyncio.run(bot.handle_message(update, make_context()))
    calls = update.message.reply_text.await_args_list
    assert len(calls) == 3 and "parse_mode" not in calls[2].kwargs
    assert "<b>" not in calls[2].args[0] and "&lt;" not in calls[2].args[0]
    assert "🩺 العنوان: Acne" in calls[2].args[0] and "<these>" in calls[2].args[0]


def test_photo_gets_text_only_reply():
    update = make_update(text=None)
    asyncio.run(bot.handle_other(update, make_context()))
    update.message.reply_text.assert_awaited_once_with(TEXT_ONLY)


def test_start_sends_welcome():
    update = make_update(text="/start")
    asyncio.run(bot.start(update, make_context()))
    update.message.reply_text.assert_awaited_once_with(WELCOME)


def test_log_has_no_message_text(caplog, monkeypatch):
    monkeypatch.setattr(config, "LOG_TEXT", False)
    with caplog.at_level(logging.INFO):
        asyncio.run(bot.handle_message(make_update("What is acne? PRIVATE-DETAIL"), make_context()))
    assert "PRIVATE-DETAIL" not in caplog.text and "<these>" not in caplog.text
    assert "kind=answer" in caplog.text and "lang=en" in caplog.text and "score=0.910" in caplog.text
    assert "llm_ms=900" in caplog.text


def test_log_text_flag(caplog, monkeypatch):
    monkeypatch.setattr(config, "LOG_TEXT", True)
    with caplog.at_level(logging.INFO):
        asyncio.run(bot.handle_message(make_update("What is acne? PRIVATE-DETAIL"), make_context()))
    assert "PRIVATE-DETAIL" in caplog.text


def test_error_is_logged_with_its_status(caplog):
    with caplog.at_level(logging.INFO):
        asyncio.run(bot.handle_message(make_update(), make_context(Outcome("error", "en", error="http 402"))))
    assert "kind=error" in caplog.text and "error=http 402" in caplog.text


def test_main_exits_without_token(monkeypatch):
    monkeypatch.delenv("TELEGRAM_TOKEN", raising=False)
    monkeypatch.setattr(config, "LLM_API_KEY", "k")
    with pytest.raises(SystemExit) as e:
        bot.main()
    assert "TELEGRAM_TOKEN" in str(e.value)


def test_main_exits_without_llm_key(monkeypatch):
    monkeypatch.setenv("TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    with pytest.raises(SystemExit) as e:
        bot.main()
    assert "DEEPSEEK_API_KEY" in str(e.value) and "123:abc" not in str(e.value)


def test_long_message_is_answered():
    long_answer = Outcome("answer", "en", answer="word " * 3000, title="Acne", category="C")
    update, context = make_update("y" * 4000), make_context(long_answer)
    asyncio.run(bot.handle_message(update, context))
    calls = update.message.reply_text.await_args_list
    assert len(calls) == 2 and len(calls[1].args[0]) <= 4096 and context.seen == ["y" * 4000]


def test_on_error_logs_the_error_type_only(caplog):
    context = SimpleNamespace(error=RuntimeError("PRIVATE-DETAIL"))
    with caplog.at_level(logging.INFO):
        asyncio.run(bot.on_error(None, context))
    assert "RuntimeError" in caplog.text and "PRIVATE-DETAIL" not in caplog.text


class Reached(Exception):
    pass


def stop_at_build(monkeypatch):
    def build(mode):
        raise Reached(mode)
    monkeypatch.setattr(bot, "build_answerer", build)


def test_excerpt_mode_starts_without_an_llm_key(monkeypatch):
    monkeypatch.setenv("TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setenv("ANSWER_MODE", "excerpt")
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    stop_at_build(monkeypatch)
    with pytest.raises(Reached) as e:
        bot.main()
    assert str(e.value) == "excerpt"


def test_llm_mode_is_the_default(monkeypatch):
    monkeypatch.setenv("TELEGRAM_TOKEN", "123:abc")
    monkeypatch.delenv("ANSWER_MODE", raising=False)
    monkeypatch.setattr(config, "LLM_API_KEY", "k")
    stop_at_build(monkeypatch)
    with pytest.raises(Reached) as e:
        bot.main()
    assert str(e.value) == "llm"


def test_unknown_answer_mode_is_refused(monkeypatch):
    monkeypatch.setenv("TELEGRAM_TOKEN", "123:abc")
    monkeypatch.setenv("ANSWER_MODE", "magic")
    with pytest.raises(SystemExit) as e:
        bot.main()
    assert "ANSWER_MODE" in str(e.value)


def test_bot_hides_the_source_lines_when_told_to():
    update, context = make_update(), make_context()
    context.bot_data["show_source"] = False
    asyncio.run(bot.handle_message(update, context))
    sent = update.message.reply_text.await_args_list[1].args[0]
    assert sent == render(ANSWER, show_source=False) and "العنوان" not in sent


def test_show_source_setting(monkeypatch):
    monkeypatch.delenv("SHOW_SOURCE", raising=False)
    assert bot.show_source() is True                                # the paper's layout unless switched off
    for off in ("0", "false", "No", " off "):
        monkeypatch.setenv("SHOW_SOURCE", off)
        assert bot.show_source() is False
    monkeypatch.setenv("SHOW_SOURCE", "1")
    assert bot.show_source() is True


def test_no_wait_message_for_a_greeting():
    update, context = make_update("شكرا"), make_context(Outcome("thanks", "ar"))
    asyncio.run(bot.handle_message(update, context))
    calls = update.message.reply_text.await_args_list
    assert len(calls) == 1 and calls[0].args[0] == render(Outcome("thanks", "ar")) and WAIT not in calls[0].args[0]


def test_next_message_gets_the_last_answers_topic():
    context = make_context()                                    # every message is answered from the "Acne" article
    asyncio.run(bot.handle_message(make_update("What is acne?"), context))
    asyncio.run(bot.handle_message(make_update("and how is it treated?"), context))
    asyncio.run(bot.handle_message(make_update("and how is it treated?", chat=8), context))     # another chat
    assert context.topics_seen == ["", "Acne", ""]


def test_too_many_messages_get_the_slow_down_reply(caplog):
    context = make_context(limiter=RateLimiter(1, 60, 0, 0))
    first, second = make_update("What is acne?"), make_update("ما هو الجرب؟")
    with caplog.at_level(logging.INFO):
        asyncio.run(bot.handle_message(first, context))
        asyncio.run(bot.handle_message(second, context))
    assert context.seen == ["What is acne?"] and "kind=limited" in caplog.text
    second.message.reply_text.assert_awaited_once_with(SLOW_DOWN["ar"])


def test_small_talk_is_not_counted_by_the_rate_limit():
    context = make_context(Outcome("thanks", "ar"), limiter=RateLimiter(1, 60, 0, 0))
    for _ in range(3):
        update = make_update("شكرا")
        asyncio.run(bot.handle_message(update, context))
        assert update.message.reply_text.await_args_list[0].args[0] == THANKS["ar"]


def test_an_answer_without_a_source_does_not_leave_the_old_topic():
    # code review 2026-12-01: "is it contagious?" after an answer with no article was answered about the one before
    context = make_context()                                    # answered from the "Acne" article
    asyncio.run(bot.handle_message(make_update("What is acne?"), context))
    seen = context.topics_seen
    context.bot_data["answerer"] = SimpleNamespace(
        answer=lambda question, topic="": (seen.append(topic), Outcome("answer", "en", answer="Some text."))[1])
    asyncio.run(bot.handle_message(make_update("and what about my nails?"), context))
    asyncio.run(bot.handle_message(make_update("is it contagious?"), context))
    assert seen == ["", "Acne", ""]
