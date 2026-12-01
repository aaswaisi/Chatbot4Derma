"""The pipeline: a question in, an Outcome out. Never raises."""
import functools
import logging
import time
from dataclasses import dataclass, field

from . import config
from .lang import detect_lang, latin_name
from .llm import LLMError
from .smalltalk import smalltalk, smalltalk_word
from .index import Hit, merge_hits
from .prompts import (ANSWER_SYSTEM, REWRITE_SYSTEM, REWRITE_TOPIC, SOURCE_GREETING, SOURCE_NONE, SOURCE_THANKS,
                      SOURCE_UNKNOWN, SOURCE_URGENT, build_user_message, parse_answer, parse_rewrite)

log = logging.getLogger(__name__)

MODES = ("llm", "excerpt")      # llm: a chat model writes the answer; excerpt: search only, no model call
EXCERPT_CHARS = 1000            # as long as the paper version's reply
OPENING_MARGIN = 0.01           # excerpt mode starts at the article's opening if it scores this close to the best
REWRITE_MAX_TOKENS = 200        # two search lines, one of them Arabic


@dataclass(frozen=True)
class Outcome:
    kind: str                       # answer | no_info | urgent | error | greeting | thanks
    lang: str                       # ar | en: the question's language
    answer: str = ""
    title: str = ""
    category: str = ""
    score: float = 0.0              # best passage's similarity
    gate: str = ""                  # for no_info: threshold | llm | unsure
    error: str = ""                 # for error: kind and status, never message text
    hits: tuple = ()                # the passages sent to the model
    timings: dict = field(default_factory=dict)


def _ms(since: float) -> int:
    return int((time.perf_counter() - since) * 1000)


def interleave_hits(*lists: list[Hit]) -> list[Hit]:
    """The lists as one, taking from each in turn (the first list first): each passage once, at its first place."""
    out, seen = [], set()
    for i in range(max(map(len, lists))):
        for hits in lists:
            if i < len(hits) and (hits[i].article, hits[i].passage) not in seen:
                seen.add((hits[i].article, hits[i].passage))
                out.append(hits[i])
    return out


class Answerer:
    def __init__(self, retriever, llm, *, threshold: float, context_passages: int = config.CONTEXT_PASSAGES,
                 rewrite: bool = False, mode: str = "llm", excerpt_min_score: float = config.EXCERPT_MIN_SCORE):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self._retriever = retriever
        self._llm = llm
        self._threshold = threshold
        self._context_passages = context_passages
        self._mode = mode
        self._excerpt_min_score = excerpt_min_score
        self._rewrite = rewrite and mode == "llm"

    def _excerpt(self, hits: list, lang: str, timings: dict) -> "Outcome":
        """The search-only reply: one passage of the best article, continued with the ones that follow it.

        A general question ("tell me about psoriasis") matches many passages of the article about equally,
        and the opening reads best; a specific one ("how is acne treated?") has a clear best passage.
        """
        best = hits[0]
        opening = next((h for h in hits if h.article == best.article and h.passage == 0), best)
        start = opening if best.score - opening.score <= OPENING_MARGIN else best
        parts, length, passage = [start.text], len(start.text), start.passage
        while True:
            passage += 1
            following = self._retriever.passage_text(start.article, passage)
            if following is None or length + 1 + len(following) > EXCERPT_CHARS:
                break
            parts.append(following)
            length += 1 + len(following)
        return Outcome("answer", lang, answer=" ".join(parts), title=start.title, category=start.category,
                       score=best.score, hits=(start,), timings=timings)

    def search(self, question: str, timings: dict, topic: str = "") -> list:
        """The passages for a question, best first.

        topic: the article title of the chat's last answer, for a message such as "and how is it treated?".

        With rewriting on, the chat model writes the question as a search line in English (and, for an Arabic
        message, in formal Arabic). Their results are taken in turn with the message's own (own first), so a
        poor rewrite can add passages but never push the message's best ones out.
        """
        lang = detect_lang(question)
        queries = [question]
        if lang == "ar" and latin_name(question):
            queries.append(latin_name(question))    # "اخبرني عن psoriasis": the name alone finds the article
        started = time.perf_counter()
        own = functools.reduce(merge_hits, self._retriever.search(queries, config.FETCH_K))
        timings["retrieve_ms"] = _ms(started)
        if not self._rewrite or not own:
            return own
        if own[0].score < self._threshold and not topic:        # off topic: no call spent on it
            return own
        system, user = REWRITE_SYSTEM[lang], question[:config.MAX_QUESTION_CHARS]
        if topic:                                               # a follow-up finds nothing by its own words
            system, user = system + REWRITE_TOPIC, f"Earlier topic in this chat: {topic}\nMessage: {user}"
        started = time.perf_counter()
        try:                                                    # temperature 0: the same message, the same lines
            reply = self._llm.chat(system, user, max_tokens=REWRITE_MAX_TOKENS, temperature=0)
        except LLMError as e:
            log.warning("query rewriting failed (%s): searching with the message alone", e)
            return own
        timings["rewrite_ms"] = _ms(started)
        lines = parse_rewrite(reply, lang)
        if not lines:
            return own
        started = time.perf_counter()
        extra = self._retriever.search(lines, config.FETCH_K)
        timings["retrieve_ms"] += _ms(started)
        return interleave_hits(own, *extra)

    def answer(self, question: str, topic: str = "") -> Outcome:
        """topic: the article title of this chat's last answer ("" if none); used only with rewriting on."""
        lang = detect_lang(question)
        question = question.strip()
        if not any(ch.isalpha() for ch in question):            # empty, "?", "👍", "123"
            return Outcome("no_info", lang, gate="threshold")
        if smalltalk(question):                                 # "شكرا", "hi": a fixed friendly line, nothing searched
            return Outcome(smalltalk(question), lang)
        timings = {}
        # No topic without the rewriter (nothing could search by it), and none for a message with a greeting or
        # thanks word: with one, "hi, is anyone there to help me?" after an answer was answered about that topic.
        topic = topic if self._rewrite and not smalltalk_word(question) else ""
        try:
            hits = self.search(question, timings, topic)
            context = tuple(hits[:self._context_passages])
            # the best of what would be sent: a follow-up scores through its rewritten line, not its own words
            if max((h.score for h in context), default=0.0) < self._threshold:
                kind = smalltalk_word(question) or "no_info"    # "thanks, that was helpful": not a question at all
                return Outcome(kind, lang, score=hits[0].score if hits else 0.0,
                               gate="threshold" if kind == "no_info" else "", timings=timings)
            if self._mode == "excerpt":
                if hits[0].score < self._excerpt_min_score:     # no model to judge a weak match: say so, don't guess
                    return Outcome("no_info", lang, score=hits[0].score, gate="unsure", timings=timings)
                return self._excerpt(hits, lang, timings)

            started = time.perf_counter()
            raw = self._llm.chat(ANSWER_SYSTEM, build_user_message(question, context, lang, topic),
                                 max_tokens=config.LLM_MAX_TOKENS, temperature=config.LLM_TEMPERATURE)
            timings["llm_ms"] = _ms(started)
            source, text = parse_answer(raw, len(context))
            common = {"score": hits[0].score, "hits": context, "timings": timings}
            if source == SOURCE_URGENT:
                return Outcome("urgent", lang, **common)
            if source == SOURCE_NONE:
                return Outcome("no_info", lang, gate="llm", **common)
            if source in (SOURCE_GREETING, SOURCE_THANKS):
                return Outcome("greeting" if source == SOURCE_GREETING else "thanks", lang, **common)
            if not text:
                return Outcome("error", lang, error="empty", **common)
            if source == SOURCE_UNKNOWN:                        # an answer, but no article to credit: show no title
                log.warning("model reply had no usable SOURCE line")
                return Outcome("answer", lang, answer=text, **common)
            chosen = context[source - 1]
            return Outcome("answer", lang, answer=text, title=chosen.title, category=chosen.category, **common)
        except LLMError as e:
            return Outcome("error", lang, error=str(e), timings=timings)
        except Exception as e:                      # the bot must answer something, whatever broke
            log.error("answer failed: %s", type(e).__name__)
            return Outcome("error", lang, error=type(e).__name__, timings=timings)
