import os

import pytest

from derma import config, evaluate
from derma.answer import Outcome
from derma.evalsets import ANSWER_CHECK, OUT_OF_SCOPE, URGENT_CHECK
from derma.evaluate import language_matches, run_answers, run_outofscope
from derma.index import Hit

SCABIES = Hit(0.89, "Scabies", "Infestations", "en", 7, 2, "Scabies itches more at night.")


class Canned:
    """An answerer that returns a preset Outcome per question (or one for all)."""

    def __init__(self, outcome=None, by_question=None):
        self.outcome, self.by_question = outcome, by_question or {}

    def answer(self, question):
        return self.by_question.get(question, self.outcome)


def good(lang="en"):
    text = "This may be scabies. See a doctor." if lang == "en" else "قد يكون هذا الجرب. يُرجى مراجعة الطبيب."
    return Outcome("answer", lang, answer=text, title="Scabies", category="Infestations", score=0.89, hits=(SCABIES,),
                   timings={"retrieve_ms": 20, "llm_ms": 800})


@pytest.mark.parametrize("question, answer, expected", [
    ("What is scabies?", "This may be scabies.", True),
    ("What is scabies?", "قد يكون هذا الجرب.", False),
    ("ما هو الجرب؟", "قد يكون هذا الجرب (scabies).", True),
    ("ما هو الجرب؟", "This may be scabies.", False),
    ("ما هو الجرب؟", "", False),
])
def test_language_matches(question, answer, expected):
    assert language_matches(question, answer) is expected


def test_answers_report_lists_question_passages_and_answer():
    text, ok = run_answers(Canned(good()), ["What is scabies?"])
    assert ok is True
    assert "What is scabies?" in text and "[1] Scabies" in text and "Scabies itches more at night." in text
    assert "This may be scabies. See a doctor." in text and "language ok: yes" in text


def test_wrong_language_answer_fails():
    text, ok = run_answers(Canned(good("en")), ["ما هو الجرب؟"])
    assert ok is False and "language ok: NO" in text


@pytest.mark.parametrize("outcome", [Outcome("error", "en", error="http 402"), Outcome("no_info", "en", gate="llm")])
def test_unanswered_question_fails(outcome):
    text, ok = run_answers(Canned(outcome), ["What is scabies?"])
    assert ok is False and outcome.kind in text


def test_outofscope_passes_when_nothing_is_answered():
    text, ok = run_outofscope(Canned(Outcome("no_info", "en", gate="llm", score=0.81)))
    assert ok is True and text.count("no_info") == 22 and "Tell me a joke" in text


def test_outofscope_fails_when_one_is_answered():
    answerer = Canned(Outcome("no_info", "en", gate="threshold"), {"Tell me a joke": good()})
    text, ok = run_outofscope(answerer)
    assert ok is False and "ANSWERED" in text


def test_outofscope_fails_on_error():
    assert run_outofscope(Canned(Outcome("error", "en", error="http 402")))[1] is False


def test_cli_writes_files_and_exit_codes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(evaluate, "_answerer", lambda **kw: Canned(good("en")))
    assert evaluate.main(["answers"]) == 1                      # the Arabic questions got English answers
    report = open(os.path.join(tmp_path, "answers.md"), encoding="utf-8").read()
    assert all(q in report for q in ANSWER_CHECK + URGENT_CHECK)
    assert evaluate.main(["outofscope"]) == 1                   # everything was answered
    assert os.path.exists(os.path.join(tmp_path, "outofscope.md"))
    monkeypatch.setattr(evaluate, "_answerer", lambda **kw: Canned(Outcome("no_info", "en", gate="llm")))
    assert evaluate.main(["outofscope"]) == 0
    assert sum(len(v) for v in OUT_OF_SCOPE.values()) == 22


def test_emergency_question_passes_with_the_urgent_reply():
    text, ok = run_answers(Canned(Outcome("urgent", "en")), [], urgent=["I cannot breathe"])
    assert ok is True and "I cannot breathe" in text and "outcome: urgent" in text


@pytest.mark.parametrize("outcome", [Outcome("no_info", "en", gate="llm"), Outcome("error", "en", error="http 402")])
def test_emergency_question_fails_without_urgent_advice(outcome):
    assert run_answers(Canned(outcome), [], urgent=["I cannot breathe"])[1] is False


def test_unwritable_output_folder_stops_before_any_model_call(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(config, "OUT_DIR", str(blocker / "out"))          # cannot be created: its parent is a file
    called = []
    monkeypatch.setattr(evaluate, "_answerer", lambda **kw: called.append(1) or Canned(good()))
    with pytest.raises(SystemExit) as e:
        evaluate.main(["answers"])
    assert "OUT_DIR" in str(e.value) and called == []


def test_outofscope_counts_a_greeting_reply_as_not_answered():
    text, ok = run_outofscope(Canned(Outcome("greeting", "en")))
    assert ok and "-> greeting" in text and "error" not in text
