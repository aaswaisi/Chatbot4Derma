import pytest

from derma.index import Hit
from derma.prompts import (ANSWER_SYSTEM, REWRITE_TOPIC, SOURCE_GREETING, SOURCE_THANKS, SOURCE_UNKNOWN, SOURCE_URGENT,
                           build_user_message, parse_answer)


def hit(title, text, score=0.9):
    return Hit(score, title, "Category", "en", 0, 0, text)


def test_user_message_numbers_passages_and_names_language():
    msg = build_user_message("ما هو الجرب؟", [hit("Scabies", "Mites burrow."), hit("الجرب", "حكة شديدة.")], "ar")
    assert msg.startswith("Question: ما هو الجرب؟\n\nPassages:\n")
    assert "[1] Scabies\nMites burrow." in msg and "[2] الجرب\nحكة شديدة." in msg
    assert msg.endswith("Answer in Arabic.")
    assert build_user_message("What is acne?", [hit("Acne", "Spots.")], "en").endswith("Answer in English.")


def test_question_is_capped():
    msg = build_user_message("x" * 4000, [hit("A", "b")], "en")
    assert "x" * 1000 in msg and "x" * 1001 not in msg


def test_system_prompt_carries_the_rules():
    for needle in ("SOURCE: n", "SOURCE: 0", "Use only what the passages say", "this may be", "urgent medical care",
                   "100 to 180 words", "no medical background", "greeting", "SOURCE: URGENT",
                   # added after reading the first real answers against their passages (2026-11-30)
                   "even when you know them to be true", "a doctor can advise on that", "one type, one group",
                   "numbers were removed", "without assuming their sex", "Do not talk about yourself", "لا يوجد شفاء تام",
                   "in the language of your answer",
                   # small talk and follow-up questions (2026-11-30)
                   "SOURCE: GREETING", "SOURCE: THANKS", "earlier topic",
                   # after the second independent read (2026-11-30): 8 of 19 answers said "a doctor can advise"
                   # although the passages named the treatment; 11 invented warning signs
                   "name them and say how they are used", "Keep the fact and drop the gap", "Only when the passages truly lack",
                   "Do not make up warning signs", "unless the person described them",
                   "about the condition the person asked about", "Do not copy technical terms", "no labels",
                   # after the 60 independently written questions (2026-11-30): 34 answers ended with two doctor
                   # sentences, 3 said what "the text" lacks, one offered a white-patch condition for brown spots
                   "one closing sentence, and only one", "does not ask it yet", "does not fit what the person describes",
                   "how doctors diagnose", "المعلومات المتاحة", "يُنصح بغسل",
                   # after the third independent read (2026-11-30): a treatment answer stopped at the mild cases,
                   # one answer added "nothing to worry about", brown spots were still answered from a white-patch article
                   "every level of treatment", "reassurance", "no passage is about a condition that matches",
                   "say plainly what it is about"):
        assert needle in ANSWER_SYSTEM


@pytest.mark.parametrize("raw, expected", [
    ("SOURCE: 2\nScabies may be the cause.", (2, "Scabies may be the cause.")),
    ("source: 2\n\n**Scabies** may be the cause.", (2, "Scabies may be the cause.")),      # Markdown marks removed
    ("SOURCE: 2\n# Scabies\n- It itches.\n* See a doctor.", (2, "Scabies\nIt itches.\nSee a doctor.")),
    ("SOURCE: [3]\nText.", (3, "Text.")),
    ("SOURCE: 0", (0, "")),
    ("SOURCE: 0\nSorry, not covered.", (0, "")),
    ("Scabies may be the cause.", (SOURCE_UNKNOWN, "Scabies may be the cause.")),           # no SOURCE line
    ("Hello! How can I help?", (SOURCE_UNKNOWN, "Hello! How can I help?")),
    ("SOURCE: 9\nText.", (SOURCE_UNKNOWN, "Text.")),                                        # out of range
    ("SOURCE: 0 - this is a greeting, not a question.", (0, "")),                           # near misses
    ("SOURCE: 0. I'm sorry, I cannot help with that.", (0, "")),
    ("SOURCE: none", (0, "")),
    ("SOURCE: 1, 2\nText.", (1, "Text.")),
    ("SOURCE: 1 This may be scabies.", (1, "This may be scabies.")),
    ("Here is my answer:\nSOURCE: 2\nText.", (2, "Text.")),
    ("المصدر: 2\nنص.", (2, "نص.")),
    ("SOURCE: URGENT", (SOURCE_URGENT, "")),
    ("source: urgent\nGo to hospital now.", (SOURCE_URGENT, "")),
    ("SOURCE: 3", (3, "")),                                                                 # empty body
    ("\n\nSOURCE: 1\n\nFirst.\n\n\n\nSecond.\n", (1, "First.\n\nSecond.")),
])
def test_parse_answer(raw, expected):
    assert parse_answer(raw, n_passages=6) == expected


def test_parse_answer_small_talk_marks():
    assert parse_answer("SOURCE: GREETING", 6) == (SOURCE_GREETING, "")
    assert parse_answer("SOURCE: thanks\n", 6) == (SOURCE_THANKS, "")
    assert len({SOURCE_GREETING, SOURCE_THANKS, SOURCE_UNKNOWN, SOURCE_URGENT, 0}) == 5


def test_user_message_carries_the_earlier_topic():
    msg = build_user_message("وشو علاجه؟", [hit("الجرب", "حكة شديدة.")], "ar", topic="الجرب")
    assert msg.startswith("Earlier topic in this chat: الجرب\nQuestion: وشو علاجه؟")
    assert "Earlier topic" not in build_user_message("ما هو الجرب؟", [hit("الجرب", "حكة.")], "ar")


def test_rewrite_topic_text():
    assert "depends on" in REWRITE_TOPIC and "ignore the earlier topic" in REWRITE_TOPIC
