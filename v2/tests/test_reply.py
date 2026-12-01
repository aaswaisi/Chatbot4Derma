import os

import pytest

from derma.answer import Outcome
from derma.reply import APOLOGY, DISCLAIMER, NO_INFO, TEXT_ONLY, UNSURE, URGENT, WAIT, WELCOME, render

PAPER_BOT = os.path.join(os.path.dirname(__file__), "..", "..", "app", "bot.py")


def test_frame_and_escaping():
    html_ = render(Outcome("answer", "en", answer="Use <cream> & rest.", title="Acne <b>", category="Follicular"))
    assert html_ == ("🩺 العنوان: <b>Acne &lt;b&gt;</b>\n📚 التصنيف: Follicular\n\n"
                     "📝 الإجابة: Use &lt;cream&gt; &amp; rest.\n\n"
                     "ℹ️ This is general information, not a diagnosis. Please see a doctor.")


def test_arabic_disclaimer():
    html_ = render(Outcome("answer", "ar", answer="قد يكون هذا الجرب.", title="الجرب", category="الإصابات"))
    assert html_.endswith("ℹ️ " + DISCLAIMER["ar"]) and "📝 الإجابة: قد يكون هذا الجرب." in html_


def test_no_category_line():
    html_ = render(Outcome("answer", "en", answer="Text.", title="Acne", category=""))
    assert "📚" not in html_ and html_.startswith("🩺 العنوان: <b>Acne</b>\n\n📝 الإجابة: Text.")


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_fixed_messages(lang):
    assert render(Outcome("no_info", lang, gate="llm")) == NO_INFO[lang]
    assert render(Outcome("error", lang, error="http 402")) == APOLOGY[lang]
    assert "402" not in render(Outcome("error", lang, error="http 402"))


@pytest.mark.parametrize("answer", ["word " * 2000, "&" * 10000, "<" * 10000])
def test_never_over_telegram_limit(answer):
    html_ = render(Outcome("answer", "en", answer=answer, title="T", category="C"))
    assert len(html_) <= 4096 and html_.endswith("ℹ️ " + DISCLAIMER["en"])
    assert "&am\n" not in html_ and "&l\n" not in html_          # no entity cut in half


def test_text_only_is_bilingual():
    assert "\n" in TEXT_ONLY and "text" in TEXT_ONLY and "النصية" in TEXT_ONLY


@pytest.mark.skipif(not os.path.exists(PAPER_BOT), reason="paper version not present")
def test_wait_and_welcome_match_the_paper_version():
    source = open(PAPER_BOT, encoding="utf-8").read()
    assert WAIT in source and WELCOME in source and len(WAIT) > 10 and len(WELCOME) > 10


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_urgent_message(lang):
    assert render(Outcome("urgent", lang)) == URGENT[lang] and "🚨" in URGENT[lang]
    assert "emergency" in URGENT["en"] and "طارئة" in URGENT["ar"]


def test_no_title_line_when_the_source_is_unknown():
    html_ = render(Outcome("answer", "en", answer="Text.", title="", category=""))
    assert html_ == "📝 الإجابة: Text.\n\nℹ️ " + DISCLAIMER["en"]


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_unsure_message_asks_for_the_condition_name(lang):
    assert render(Outcome("no_info", lang, gate="unsure", score=0.85)) == UNSURE[lang] != NO_INFO[lang]
    assert "name of the condition" in UNSURE["en"] and "اسم الحالة" in UNSURE["ar"]


def test_source_lines_can_be_hidden():
    o = Outcome("answer", "ar", answer="قد يكون هذا الجرب.", title="الجرب", category="الإصابات")
    hidden = render(o, show_source=False)
    assert "العنوان" not in hidden and "التصنيف" not in hidden and "الإصابات" not in hidden
    assert hidden == f"قد يكون هذا الجرب.\n\nℹ️ {DISCLAIMER['ar']}"          # the answer alone: no label either
    assert "📝 الإجابة:" in render(o)
    assert render(Outcome("answer", "en", answer="Use <cream>.", title="Acne"), show_source=False).startswith("Use &lt;cream&gt;.")
    assert "العنوان" in render(o)                                  # shown unless switched off


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_greeting_and_thanks_replies(lang):
    from derma.reply import GREETING, THANKS
    assert render(Outcome("greeting", lang)) == GREETING[lang] != NO_INFO[lang]
    assert render(Outcome("thanks", lang)) == THANKS[lang] != GREETING[lang]
    assert "العفو" in THANKS["ar"] and "welcome" in THANKS["en"].lower()
