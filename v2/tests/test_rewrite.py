from derma.answer import Answerer, interleave_hits
from derma.evaluate import evaluate_rewrite, rewrite_verdict
from derma.index import Hit, merge_hits
from derma.llm import LLMError
from derma.prompts import REWRITE_SYSTEM, parse_rewrite

ECZEMA = Hit(0.90, "Eczema", "Dermatitis", "en", 4, 0, "Eczema is an itchy rash.")
SCABIES = Hit(0.88, "Scabies", "Infestations", "en", 7, 2, "Scabies itches more at night.")
SCABIES_BETTER = Hit(0.95, "Scabies", "Infestations", "en", 7, 2, "Scabies itches more at night.")
ACNE = Hit(0.70, "Acne", "Follicular", "en", 1, 0, "Acne causes spots.")
JARAB = Hit(0.60, "الجرب", "الإصابة", "ar", 9, 0, "الجرب يسبب حكة.")


class Retriever:
    """Returns preset hits per query text; unknown queries get the default list."""

    def __init__(self, by_query=None, default=(ECZEMA, SCABIES)):
        self.by_query, self.default, self.queries = by_query or {}, default, []

    def search(self, queries, k=30):
        self.queries.append(list(queries))
        return [list(self.by_query.get(q, self.default)) for q in queries]


class LLM:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, system, user, *, max_tokens, temperature=0.2):
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens, "temperature": temperature})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_merge_keeps_best_score_per_passage():
    merged = merge_hits([ECZEMA, SCABIES], [SCABIES_BETTER, ACNE])
    assert merged == [SCABIES_BETTER, ECZEMA, ACNE]


def test_interleave_takes_from_every_list_in_turn():
    assert interleave_hits([ECZEMA, SCABIES], [SCABIES_BETTER, ACNE]) == [ECZEMA, SCABIES_BETTER, ACNE]
    assert interleave_hits([ECZEMA, SCABIES, ACNE], []) == [ECZEMA, SCABIES, ACNE]
    assert interleave_hits([ECZEMA], [ACNE, SCABIES]) == [ECZEMA, ACNE, SCABIES]
    assert interleave_hits([ECZEMA, SCABIES], [JARAB], [SCABIES_BETTER, ACNE]) == [ECZEMA, JARAB, SCABIES_BETTER, ACNE]
    assert interleave_hits([ECZEMA]) == [ECZEMA]


def test_arabic_message_is_searched_in_its_own_words_in_formal_arabic_and_in_english():
    retriever = Retriever({"الجرب، حكة ليلية": [JARAB], "scabies, itching at night": [SCABIES_BETTER, ACNE]})
    llm = LLM("scabies, itching at night\nالجرب، حكة ليلية", "SOURCE: 3\nThis may be scabies.")
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("أعاني من حكة في الليل")
    assert retriever.queries == [["أعاني من حكة في الليل"], ["الجرب، حكة ليلية", "scabies, itching at night"]]
    assert llm.calls[0]["system"] == REWRITE_SYSTEM["ar"] and llm.calls[0]["user"] == "أعاني من حكة في الليل"
    assert llm.calls[0]["max_tokens"] == 200
    assert llm.calls[0]["temperature"] == 0             # the same message should give the same search lines
    assert o.hits == (ECZEMA, JARAB, SCABIES_BETTER, ACNE) and "rewrite_ms" in o.timings
    assert (o.kind, o.title, o.score, o.lang) == ("answer", "Scabies", 0.90, "ar")      # score: the message's own best


def test_english_message_gets_one_english_search_line():
    retriever = Retriever({"scabies, itching at night": [SCABIES_BETTER, ACNE]})
    llm = LLM("scabies, itching at night\nالجرب، حكة ليلية", "SOURCE: 2\nThis may be scabies.")
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("I itch at night")
    assert retriever.queries == [["I itch at night"], ["scabies, itching at night"]]
    assert llm.calls[0]["system"] == REWRITE_SYSTEM["en"]
    assert o.hits == (ECZEMA, SCABIES_BETTER, ACNE) and o.title == "Scabies"


def test_parse_rewrite():
    two = "Acne, pimples, treatment\nحب الشباب، بثور، العلاج"
    assert parse_rewrite(two, "ar") == ["حب الشباب، بثور، العلاج", "Acne, pimples, treatment"]
    assert parse_rewrite(two, "en") == ["Acne, pimples, treatment"]
    # both languages on one line: split where the Arabic starts
    assert parse_rewrite("Angular cheilitis, treatment; التهاب الشفة الزاوي، العلاج", "ar") == [
        "التهاب الشفة الزاوي، العلاج", "Angular cheilitis, treatment"]
    # a Latin name inside the Arabic line stays in it
    assert parse_rewrite("Scabies, itch\n\nالجرب (Sarcoptes scabiei)، حكة", "ar") == [
        "الجرب (Sarcoptes scabiei)، حكة", "Scabies, itch"]
    assert parse_rewrite("حب الشباب، بثور", "ar") == ["حب الشباب، بثور"]            # no English line
    assert parse_rewrite("NONE", "en") == [] and parse_rewrite("...", "ar") == [] and parse_rewrite("", "en") == []
    assert len(parse_rewrite("acne " * 200, "en")[0]) <= 300


def test_rewriter_cannot_refuse_a_question():
    retriever, llm = Retriever(), LLM("NONE", "SOURCE: 1\nThis may be eczema.")
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("What is Scorad?")
    assert (o.kind, o.title) == ("answer", "Eczema") and retriever.queries == [["What is Scorad?"]]
    assert len(llm.calls) == 2


def test_no_rewrite_call_for_a_message_under_the_threshold():
    retriever, llm = Retriever(default=(ACNE,)), LLM("acne")                 # best score 0.70
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("What is the capital of France?")
    assert (o.kind, o.gate) == ("no_info", "threshold") and llm.calls == []


def test_rewrite_prompt():
    assert set(REWRITE_SYSTEM) == {"en", "ar"}
    for prompt in REWRITE_SYSTEM.values():
        assert "in English" in prompt and "wants to know" in prompt and "NONE" not in prompt
        # a line naming several conditions finds articles that list them all, not the condition's own article
        assert "the one skin condition" in prompt and "in a few words" in prompt and "up to three" not in prompt
    assert "formal medical Arabic" in REWRITE_SYSTEM["ar"] and "Arabic" not in REWRITE_SYSTEM["en"]


def test_rewrite_failure_falls_back():
    retriever, llm = Retriever(), LLM(LLMError("timeout"), "SOURCE: 2\nThis may be scabies.")
    o = Answerer(retriever, llm, threshold=0.75, rewrite=True).answer("I itch at night")
    assert (o.kind, o.title) == ("answer", "Scabies") and retriever.queries == [["I itch at night"]]


def test_rewrite_off_makes_one_llm_call():
    retriever, llm = Retriever(), LLM("SOURCE: 1\nThis may be eczema.")
    Answerer(retriever, llm, threshold=0.75).answer("I itch at night")
    assert len(llm.calls) == 1 and retriever.queries == [["I itch at night"]]


def test_rewrite_verdict():
    base = {"symptom_ar_top3": 3, "symptom_en_top3": 8, "title_ar_top1": 0.93, "title_en_top1": 0.98}
    better = {"symptom_ar_top3": 7, "symptom_en_top3": 10, "title_ar_top1": 0.90, "title_en_top1": 0.97}
    assert rewrite_verdict(base, better) is True
    assert rewrite_verdict(base, {**better, "symptom_en_top3": 8}) is False      # English did not rise
    assert rewrite_verdict(base, {**better, "title_ar_top1": 0.84}) is False     # Arabic title test fell under the mark


def test_evaluate_rewrite_reports_both_runs():
    class EchoLLM:                                   # rewrites every message to the same harmless query
        def chat(self, system, user, *, max_tokens, temperature=0.2):
            return "eczema, itchy rash"

    class Titles(Retriever):
        def titles(self):
            return [(4, "Eczema", "en"), (7, "Scabies", "en"), (1, "الجرب", "ar")]

    result = evaluate_rewrite(Titles(), EchoLLM(), title_step=1)
    assert set(result) == {"without", "with", "switch_on"} and result["switch_on"] is False
    assert result["without"]["title_en_n"] == 8 and result["with"]["title_ar_n"] == 6
    assert "blocked_real" not in result["with"]                    # the rewriter can no longer refuse a question
    assert {"colloquial_top1", "colloquial_top3"} <= set(result["with"]) and result["without"]["colloquial_n"] == 16
