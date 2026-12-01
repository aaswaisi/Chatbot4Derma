import pytest

from derma.answer import Answerer, Outcome
from derma.index import Hit
from derma.llm import LLMError
from derma.prompts import REWRITE_SYSTEM, REWRITE_TOPIC


class StubRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def search(self, queries, k=30):
        self.queries.append(list(queries))
        if isinstance(self.hits, Exception):
            raise self.hits
        return [list(self.hits) for _ in queries]


class StubLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, system, user, *, max_tokens, temperature=0.2):
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


ECZEMA = Hit(0.90, "Eczema", "Dermatitis", "en", 4, 0, "Eczema is an itchy rash.")
SCABIES = Hit(0.88, "Scabies", "Infestations", "en", 7, 2, "Scabies itches more at night.")


def make(hits=(ECZEMA, SCABIES), reply="SOURCE: 2\nIt may be scabies.", threshold=0.75, **kw):
    retriever, llm = StubRetriever(hits), StubLLM(reply)
    return Answerer(retriever, llm, threshold=threshold, **kw), retriever, llm


def test_answer_uses_the_source_article():
    answerer, retriever, llm = make()
    o = answerer.answer("I itch at night")
    assert (o.kind, o.title, o.category, o.answer, o.lang) == ("answer", "Scabies", "Infestations", "It may be scabies.", "en")
    assert o.score == 0.90 and o.hits == (ECZEMA, SCABIES) and retriever.queries == [["I itch at night"]]
    assert "Question: I itch at night" in llm.calls[0]["user"] and llm.calls[0]["user"].endswith("Answer in English.")


def test_below_threshold_skips_the_llm():
    answerer, _, llm = make(hits=(Hit(0.60, "Eczema", "D", "en", 4, 0, "t"),))
    o = answerer.answer("What is the capital of France?")       # "Hello" is a greeting now and is never searched
    assert (o.kind, o.gate, o.score) == ("no_info", "threshold", 0.60) and llm.calls == []


def test_source_zero_is_no_info():
    answerer, _, _ = make(reply="SOURCE: 0")
    o = answerer.answer("What is the capital of France?")
    assert (o.kind, o.gate, o.answer, o.title) == ("no_info", "llm", "", "")


def test_arabic_question_sets_lang():
    answerer, _, llm = make(reply="SOURCE: 1\nقد يكون هذا إكزيما.")
    o = answerer.answer("ما هو علاج eczema")
    assert o.lang == "ar" and o.kind == "answer" and llm.calls[0]["user"].endswith("Answer in Arabic.")


def test_llm_error_becomes_error_outcome():
    answerer, _, _ = make(reply=LLMError("http", 402))
    o = answerer.answer("What is eczema?")
    assert (o.kind, o.error, o.lang) == ("error", "http 402", "en")


def test_empty_body_becomes_error_outcome():
    answerer, _, _ = make(reply="SOURCE: 2")
    o = answerer.answer("What is eczema?")
    assert (o.kind, o.error) == ("error", "empty")


def test_retriever_failure_becomes_error_outcome():
    answerer, _, llm = make(hits=RuntimeError("index gone"))
    o = answerer.answer("What is eczema?")
    assert (o.kind, o.error) == ("error", "RuntimeError") and llm.calls == []


def test_only_context_passages_are_sent():
    hits = tuple(Hit(0.9 - i / 100, f"T{i}", "C", "en", i, 0, f"text {i}") for i in range(30))
    answerer, _, llm = make(hits=hits, reply="SOURCE: 6\nAnswer.", context_passages=6)
    o = answerer.answer("question")
    assert "[6] T5" in llm.calls[0]["user"] and "[7]" not in llm.calls[0]["user"]
    assert o.title == "T5" and len(o.hits) == 6


@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_blank_question(blank):
    answerer, retriever, llm = make()
    o = answerer.answer(blank)
    assert (o.kind, o.gate) == ("no_info", "threshold") and retriever.queries == [] and llm.calls == []


def test_timings_recorded():
    answerer, _, _ = make()
    o = answerer.answer("I itch at night")
    assert set(o.timings) == {"retrieve_ms", "llm_ms"} and all(v >= 0 for v in o.timings.values())


def test_long_question_is_capped_for_the_llm_only():
    answerer, retriever, llm = make()
    answerer.answer("y" * 4000)
    assert "y" * 1001 not in llm.calls[0]["user"] and retriever.queries == [["y" * 4000]]


def test_outcome_defaults():
    o = Outcome("no_info", "en")
    assert (o.answer, o.title, o.category, o.score, o.gate, o.error, o.hits, o.timings) == ("", "", "", 0.0, "", "", (), {})


@pytest.mark.parametrize("reply", ["It may be scabies.", "SOURCE: 9\nIt may be scabies."])
def test_unknown_source_shows_no_title(reply):
    answerer, _, _ = make(reply=reply)
    o = answerer.answer("I itch at night")
    assert (o.kind, o.answer, o.title, o.category) == ("answer", "It may be scabies.", "", "")


def test_urgent_marker_becomes_urgent_outcome():
    answerer, _, _ = make(reply="SOURCE: URGENT")
    o = answerer.answer("لا أستطيع التنفس")
    assert (o.kind, o.lang, o.answer, o.title) == ("urgent", "ar", "", "")


def test_arabic_question_with_an_english_name_also_searches_the_name():
    psoriasis = Hit(0.89, "Psoriasis", "Scaly", "en", 9, 0, "Psoriasis causes scaly plaques.")

    class ByQuery(StubRetriever):
        def search(self, queries, k=30):
            self.queries.append(list(queries))
            return [[psoriasis] if q == "psoriasis" else [ECZEMA, SCABIES] for q in queries]

    retriever, llm = ByQuery(None), StubLLM("SOURCE: 2\nقد تكون هذه صدفية.")
    o = Answerer(retriever, llm, threshold=0.75).answer("اخبرني عن psoriasis")
    assert retriever.queries == [["اخبرني عن psoriasis", "psoriasis"]]
    assert o.hits == (ECZEMA, psoriasis, SCABIES) and (o.title, o.lang) == ("Psoriasis", "ar")


@pytest.mark.parametrize("question, queries", [
    ("What is psoriasis?", [["What is psoriasis?"]]),                 # English: one search
    ("ما هو الجرب؟", [["ما هو الجرب؟"]]),                              # Arabic only: one search
    ("ما هو علاج ال B12؟", [["ما هو علاج ال B12؟"]]),                  # too little Latin text to be a name
    ("اخبرني عن atopic dermatitis من فضلك", [["اخبرني عن atopic dermatitis من فضلك", "atopic dermatitis"]]),
])
def test_second_search_only_for_a_latin_name_inside_arabic(question, queries):
    answerer, retriever, _ = make(reply="SOURCE: 1\nنص.")
    answerer.answer(question)
    assert retriever.queries == queries


@pytest.mark.parametrize("message", ["👍", "?", "...", "123"])
def test_message_without_letters_is_no_info(message):
    answerer, retriever, llm = make()
    o = answerer.answer(message)
    assert (o.kind, o.gate) == ("no_info", "threshold") and retriever.queries == [] and llm.calls == []


class WithPassages(StubRetriever):
    """A retriever that can also hand back a passage by its place in the article."""

    def __init__(self, hits, passages):
        super().__init__(hits)
        self.passages = passages

    def passage_text(self, article, passage):
        return self.passages.get((article, passage))


def excerpt_answerer(hits=(SCABIES, ECZEMA), passages=None, threshold=0.75):
    retriever = WithPassages(hits, passages or {})
    return Answerer(retriever, None, threshold=threshold, mode="excerpt"), retriever


def test_excerpt_mode_replies_with_the_best_passage_and_what_follows_it():
    answerer, _ = excerpt_answerer(passages={(7, 3): "It is treated with a cream.", (7, 4): "x" * 990})
    o = answerer.answer("How is scabies treated?")
    assert (o.kind, o.title, o.category, o.lang) == ("answer", "Scabies", "Infestations", "en")
    assert o.answer == "Scabies itches more at night. It is treated with a cream."      # the 990-character one would pass 1,000
    assert o.hits == (SCABIES,) and o.score == 0.88 and "llm_ms" not in o.timings


def test_excerpt_mode_last_passage_of_an_article():
    answerer, _ = excerpt_answerer()
    assert answerer.answer("How is scabies treated?").answer == "Scabies itches more at night."


def test_excerpt_mode_keeps_the_threshold_gate():
    answerer, _ = excerpt_answerer(hits=(Hit(0.60, "Eczema", "D", "en", 4, 0, "t"),))
    o = answerer.answer("What is the capital of France?")
    assert (o.kind, o.gate) == ("no_info", "threshold")


def test_excerpt_mode_arabic_question():
    arabic = Hit(0.89, "الجرب", "الإصابة", "ar", 3, 0, "الجرب مرض جلدي معدٍ.")
    answerer, _ = excerpt_answerer(hits=(arabic,))
    o = answerer.answer("اخبرني عن مرض الجرب")
    assert (o.kind, o.lang, o.title, o.answer) == ("answer", "ar", "الجرب", "الجرب مرض جلدي معدٍ.")


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        Answerer(StubRetriever(()), None, threshold=0.75, mode="magic")


def test_excerpt_mode_prefers_the_article_opening_when_it_matches_about_as_well():
    best = Hit(0.882, "Psoriasis", "Scaly", "en", 9, 16, "Assessment may include a waist measurement.")
    opening = Hit(0.881, "Psoriasis", "Scaly", "en", 9, 0, "Psoriasis is a chronic skin condition.")
    answerer, _ = excerpt_answerer(hits=(best, ECZEMA, opening), passages={(9, 1): "It has several types."})
    o = answerer.answer("Tell me about psoriasis")
    assert o.answer == "Psoriasis is a chronic skin condition. It has several types."
    assert o.hits == (opening,) and o.score == 0.882 and o.title == "Psoriasis"


def test_excerpt_mode_keeps_the_best_passage_when_it_matches_clearly_better():
    best = Hit(0.876, "Acne", "Follicular", "en", 9, 6, "Antibiotics can improve acne.")
    opening = Hit(0.841, "Acne", "Follicular", "en", 9, 0, "Acne is a common disorder.")
    answerer, _ = excerpt_answerer(hits=(best, opening))
    o = answerer.answer("How is acne treated?")
    assert o.answer == "Antibiotics can improve acne." and o.hits == (best,)


def test_excerpt_mode_ignores_the_opening_of_another_article():
    other_opening = Hit(0.879, "Eczema", "Dermatitis", "en", 4, 0, "Eczema is an itchy rash.")
    answerer, _ = excerpt_answerer(hits=(SCABIES, other_opening))
    assert answerer.answer("I itch at night").answer == "Scabies itches more at night."


def test_excerpt_mode_does_not_answer_a_weak_match():
    weak = Hit(0.853, "IgE tests", "Tests", "en", 5, 10, "These include food mixes.")
    answerer, _ = excerpt_answerer(hits=(weak,))
    o = answerer.answer("I have spots on my face, what do I do")
    assert (o.kind, o.gate, o.answer, o.title, o.score) == ("no_info", "unsure", "", "", 0.853)


def test_excerpt_mode_minimum_score_is_a_setting():
    weak = Hit(0.853, "IgE tests", "Tests", "en", 5, 10, "These include food mixes.")
    answerer = Answerer(WithPassages((weak,), {}), None, threshold=0.75, mode="excerpt", excerpt_min_score=0.85)
    assert answerer.answer("I have spots on my face").kind == "answer"


def test_llm_mode_leaves_weak_matches_to_the_model():
    weak = Hit(0.853, "Acne", "Follicular", "en", 5, 0, "Acne causes spots.")
    answerer, _, llm = make(hits=(weak,), reply="SOURCE: 1\nIt may be acne.")
    o = answerer.answer("I have spots on my face")
    assert (o.kind, o.title) == ("answer", "Acne") and len(llm.calls) == 1


@pytest.mark.parametrize("question, kind, lang", [("شكرا", "thanks", "ar"), ("Thank you!", "thanks", "en"),
                                                    ("مرحبا", "greeting", "ar"), ("Hi", "greeting", "en")])
@pytest.mark.parametrize("mode", ["llm", "excerpt"])
def test_greetings_and_thanks_are_not_searched(question, kind, lang, mode):
    answerer, retriever, llm = make(mode=mode, rewrite=True)
    o = answerer.answer(question)
    assert (o.kind, o.lang) == (kind, lang) and retriever.queries == [] and llm.calls == []


class ByQuery(StubRetriever):
    """A weak match for the message itself, the scabies passage for a search line that names scabies."""

    def search(self, queries, k=30):
        self.queries.append(list(queries))
        weak = Hit(0.70, "Eczema", "Dermatitis", "en", 4, 0, "Eczema is an itchy rash.")
        return [[SCABIES] if "scabies" in q else [weak] for q in queries]


def test_follow_up_is_searched_and_answered_with_the_earlier_topic():
    retriever, llm = ByQuery(None), StubLLM("scabies treatment", "SOURCE: 2\nIt is treated with a cream.")
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("and how is it treated?", topic="Scabies")
    assert (o.kind, o.title) == ("answer", "Scabies")
    assert retriever.queries == [["and how is it treated?"], ["scabies treatment"]]
    assert llm.calls[0]["system"] == REWRITE_SYSTEM["en"] + REWRITE_TOPIC
    assert llm.calls[0]["user"] == "Earlier topic in this chat: Scabies\nMessage: and how is it treated?"
    assert llm.calls[1]["user"].startswith("Earlier topic in this chat: Scabies\nQuestion: and how is it treated?")


def test_without_a_topic_the_same_message_is_not_rewritten():
    retriever, llm = ByQuery(None), StubLLM("scabies treatment")
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("and how is it treated?")
    assert (o.kind, o.gate) == ("no_info", "threshold") and llm.calls == []


def test_topic_is_not_used_without_rewriting():
    answerer, _, llm = make()
    o = answerer.answer("I itch at night", topic="Scabies")
    assert o.kind == "answer" and "Earlier topic" not in llm.calls[0]["user"]


def test_a_thanks_that_is_not_about_skin_gets_the_thanks_reply():
    answerer, _, llm = make(hits=(Hit(0.60, "Eczema", "D", "en", 4, 0, "t"),))
    assert answerer.answer("thanks a lot, that was really helpful!").kind == "thanks"
    assert answerer.answer("مرحبا يا دكتور كيف صحتك اليوم").kind == "greeting"
    assert answerer.answer("What is the capital of France?").kind == "no_info" and llm.calls == []


@pytest.mark.parametrize("reply, kind", [("SOURCE: GREETING", "greeting"), ("SOURCE: THANKS", "thanks"),
                                         ("source: thanks.", "thanks")])
def test_model_can_call_a_message_small_talk(reply, kind):
    answerer, _, _ = make(reply=reply)
    o = answerer.answer("your explanation of my itch was clear, much appreciated")
    assert (o.kind, o.answer) == (kind, "")


def test_small_talk_right_after_an_answer_is_not_read_as_a_follow_up():
    # found on 2026-11-30: with a topic kept, "hi there, is anyone available to help me?" was answered about scabies
    retriever, llm = ByQuery(None), StubLLM("scabies treatment", "SOURCE: 2\nScabies is treated with a cream.")
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("hi there, is anyone available to help me?", topic="Scabies")
    assert o.kind == "greeting" and llm.calls == []


def test_a_message_with_a_thanks_word_is_judged_without_the_topic():
    retriever, llm = StubRetriever((ECZEMA, SCABIES)), StubLLM("eczema", "SOURCE: THANKS")
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("thanks, the itch advice was clear", topic="Scabies")
    assert o.kind == "thanks" and llm.calls[0]["system"] == REWRITE_SYSTEM["en"]
    assert all("Earlier topic" not in call["user"] for call in llm.calls)


def test_a_levantine_follow_up_keeps_its_topic():
    # "هلأ" (now) must not be taken for "هلا" (hello): the follow-up would lose its topic
    retriever, llm = ByQuery(None), StubLLM("scabies treatment", "SOURCE: 2\nIt is treated with a cream.")
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("كيف بعالجها هلأ؟", topic="Scabies")
    assert o.kind == "answer" and llm.calls[0]["user"].startswith("Earlier topic in this chat: Scabies")
