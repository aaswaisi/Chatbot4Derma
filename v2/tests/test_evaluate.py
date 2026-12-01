import pytest

from derma.data import Article
from derma.evalsets import (ANSWER_CHECK, COLLOQUIAL, OUT_OF_SCOPE, SYMPTOMS, URGENT_CHECK, strip_title,
                            title_questions)
from derma.evaluate import evaluate_retrieval
from derma.index import Retriever, build_index

ARTS = [
    Article(0, "Scabies", "Infestations", "A", "en", "Scabies is an itchy mite infestation of the skin. " * 20),
    Article(1, "Acne", "Follicular disorder", "A", "en", "Acne causes pimples and blackheads on the face. " * 20),
    Article(2, "الجرب", "الإصابات", "A", "ar", "الجرب مرض جلدي يسبب الحكة الشديدة في الليل. " * 20),
]


@pytest.fixture
def fake_retriever(tmp_path, fake):
    build_index(ARTS, fake, str(tmp_path))
    return Retriever(fake, str(tmp_path))


def test_strip_title():
    assert strip_title("حَبُّ الشّبَاب") == "حب الشباب"
    assert strip_title("الشرى: نظرة عامة") == "الشرى نظرة عامة"


def test_title_questions_counts():
    qs = title_questions([(0, "Scabies", "en"), (1, "حَبُّ الشّبَاب", "ar")])
    assert len(qs) == 4 + 6 and ("What is Scabies?", 0) in qs and ("اخبرني عن مرض حب الشباب", 1) in qs


def test_evaluate_retrieval_shape(fake_retriever):
    r = evaluate_retrieval(fake_retriever, threshold=0.0)
    assert r["blocked_real"] == 0 and 0 <= r["title_en_top1"] <= 1 and len(r["oos_scores"]["ar"]) == 11
    assert r["title_en_n"] == 8 and r["title_ar_n"] == 6
    assert r["title_en_top1"] == 1.0          # "What is Scabies?" shares its only content word with one article
    assert r["oos_blocked"] == {"en": 0, "ar": 0}


def test_threshold_counts_blocked(fake_retriever):
    r = evaluate_retrieval(fake_retriever, threshold=2.0)
    assert r["blocked_real"] == 8 + 6 + 24 and r["oos_blocked"] == {"en": 11, "ar": 11}


def test_sets_are_complete():
    assert len(SYMPTOMS) == 24 and len(ANSWER_CHECK) == 19 and all(len(v) == 11 for v in OUT_OF_SCOPE.values())
    assert "اخبرني عن psoriasis" in ANSWER_CHECK and "Hi" in OUT_OF_SCOPE["en"] and "شكرا" in OUT_OF_SCOPE["ar"]
    assert len(URGENT_CHECK) == 2
    assert sum(1 for q, _ in SYMPTOMS if any("؀" <= ch <= "ۿ" for ch in q)) == 12
    assert all(isinstance(acc, set) and acc for _, acc in SYMPTOMS)


def test_colloquial_set():
    assert len(COLLOQUIAL) == 16 and "عندي حبوب في وجهي شو حلهم" in [q for q, _ in COLLOQUIAL]
    assert all(isinstance(acc, set) and acc for _, acc in COLLOQUIAL)
    assert all(any("\u0600" <= ch <= "\u06ff" for ch in q) for q, _ in COLLOQUIAL)


def test_evaluate_retrieval_reports_colloquial_questions(fake_retriever):
    r = evaluate_retrieval(fake_retriever, threshold=0.0)
    assert r["colloquial_n"] == 16 and 0 <= r["colloquial_top1"] <= r["colloquial_top3"] <= 16
    assert len(r["colloquial_misses"]) == 16 - r["colloquial_top1"]
    assert r["blocked_real"] == 0
