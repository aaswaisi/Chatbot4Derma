"""Measurements. Usage: python -m derma.evaluate retrieval | answers | outofscope | rewrite

`retrieval` needs no chat model. The other three call it and need a working key.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from . import config
from .answer import Answerer
from .evalsets import ANSWER_CHECK, COLLOQUIAL, OUT_OF_SCOPE, SYMPTOMS, URGENT_CHECK, title_questions
from .index import top_articles
from .lang import detect_lang

PASS_AR, PASS_EN = 0.85, 0.95


def _search_all(retriever, questions: list[str], batch: int = 64) -> list[list]:
    out = []
    for i in range(0, len(questions), batch):
        out.extend(retriever.search(questions[i:i + batch]))
    return out


def _colloquial(hits_list: list) -> dict:
    """How many everyday-dialect questions get an accepted article first, or in the first three."""
    top1 = top3 = 0
    misses = []
    for (question, accepted), hits in zip(COLLOQUIAL, hits_list):
        first = [h.title for h in top_articles(hits or [], 3)]
        top1 += bool(first) and first[0] in accepted
        top3 += any(t in accepted for t in first)
        if not first or first[0] not in accepted:
            misses.append(f"{question} -> {first[0] if first else 'nothing'}")
    return {"colloquial_top1": top1, "colloquial_top3": top3, "colloquial_n": len(COLLOQUIAL),
            "colloquial_misses": misses}


def evaluate_retrieval(retriever, threshold: float) -> dict:
    """Title test, symptom test and out-of-scope scores, on retrieval alone."""
    titles = retriever.titles()
    lang_of = {number: lang for number, _, lang in titles}

    questions = title_questions(titles)
    title_hits = _search_all(retriever, [q for q, _ in questions])
    top1 = {"ar": [], "en": []}
    top3 = {"ar": [], "en": []}
    title_scores = []
    for (_, target), hits in zip(questions, title_hits):
        first = [h.article for h in top_articles(hits, 3)]
        top1[lang_of[target]].append(first[:1] == [target])
        top3[lang_of[target]].append(target in first)
        title_scores.append(hits[0].score)

    symptom_hits = _search_all(retriever, [q for q, _ in SYMPTOMS])
    s1 = {"ar": 0, "en": 0}
    s3 = {"ar": 0, "en": 0}
    symptom_scores, misses = [], []
    for (question, accepted), hits in zip(SYMPTOMS, symptom_hits):
        lang = detect_lang(question)
        first = [h.title for h in top_articles(hits, 3)]
        s1[lang] += first[0] in accepted
        s3[lang] += any(t in accepted for t in first)
        symptom_scores.append(hits[0].score)
        if first[0] not in accepted:
            misses.append(f"{question} -> {first[0]}")

    oos_scores = {lang: [round(hits[0].score, 4) for hits in _search_all(retriever, qs)]
                  for lang, qs in OUT_OF_SCOPE.items()}
    share = lambda flags: sum(flags) / len(flags) if flags else 0.0
    return {
        "threshold": threshold,
        "title_ar_top1": share(top1["ar"]), "title_ar_top3": share(top3["ar"]), "title_ar_n": len(top1["ar"]),
        "title_en_top1": share(top1["en"]), "title_en_top3": share(top3["en"]), "title_en_n": len(top1["en"]),
        "symptom_ar_top1": s1["ar"], "symptom_ar_top3": s3["ar"],
        "symptom_en_top1": s1["en"], "symptom_en_top3": s3["en"],
        "min_score_title": round(min(title_scores), 4), "min_score_symptom": round(min(symptom_scores), 4),
        "blocked_real": sum(s < threshold for s in title_scores + symptom_scores),
        "oos_blocked": {lang: sum(s < threshold for s in scores) for lang, scores in oos_scores.items()},
        "oos_scores": oos_scores,
        "symptom_misses": misses,
        **_colloquial(_search_all(retriever, [q for q, _ in COLLOQUIAL])),
    }


def rewrite_verdict(without: dict, with_: dict) -> bool:
    """Switch query rewriting on only if symptom top-3 rises in both languages and the title marks hold."""
    return (with_["symptom_ar_top3"] > without["symptom_ar_top3"]
            and with_["symptom_en_top3"] > without["symptom_en_top3"]
            and with_["title_ar_top1"] >= PASS_AR and with_["title_en_top1"] >= PASS_EN)


def evaluate_rewrite(retriever, llm, title_step: int = 10, workers: int = 4) -> dict:
    """The symptom test and every title_step-th title question, without and with query rewriting."""
    lang_of = {number: lang for number, _, lang in retriever.titles()}
    questions = title_questions(retriever.titles())[::title_step]

    def measure(rewrite: bool) -> dict:
        answerer = Answerer(retriever, llm, threshold=0.0, rewrite=rewrite)
        search = lambda q: answerer.search(q, {})
        with ThreadPoolExecutor(workers) as pool:
            title_hits = list(pool.map(search, [q for q, _ in questions]))
            symptom_hits = list(pool.map(search, [q for q, _ in SYMPTOMS]))
            colloquial_hits = list(pool.map(search, [q for q, _ in COLLOQUIAL]))
        top1 = {"ar": [], "en": []}
        for (_, target), hits in zip(questions, title_hits):
            top1[lang_of[target]].append(bool(hits) and hits[0].article == target)
        s1 = {"ar": 0, "en": 0}
        s3 = {"ar": 0, "en": 0}
        for (question, accepted), hits in zip(SYMPTOMS, symptom_hits):
            first = [h.title for h in top_articles(hits or [], 3)]
            lang = detect_lang(question)
            s1[lang] += bool(first) and first[0] in accepted
            s3[lang] += any(t in accepted for t in first)
        share = lambda flags: sum(flags) / len(flags) if flags else 0.0
        return {
            "title_ar_top1": share(top1["ar"]), "title_ar_n": len(top1["ar"]),
            "title_en_top1": share(top1["en"]), "title_en_n": len(top1["en"]),
            "symptom_ar_top1": s1["ar"], "symptom_ar_top3": s3["ar"],
            "symptom_en_top1": s1["en"], "symptom_en_top3": s3["en"],
            **{k: v for k, v in _colloquial(colloquial_hits).items() if k != "colloquial_misses"},
        }

    without, with_ = measure(False), measure(True)
    return {"without": without, "with": with_, "switch_on": rewrite_verdict(without, with_)}


def language_matches(question: str, answer: str) -> bool:
    """Is the answer in the question's language? Arabic answers may carry a few Latin terms."""
    letters = [ch for ch in answer if ch.isalpha()]
    if not letters:
        return False
    arabic = sum("\u0600" <= ch <= "\u06ff" for ch in letters) / len(letters)
    return arabic >= 0.5 if detect_lang(question) == "ar" else arabic <= 0.2


def run_answers(answerer, questions: list[str], urgent=()) -> tuple[str, bool]:
    """Answer each question and write up what the model was shown and what it said. (report, all good)

    `urgent` questions describe an emergency: the fixed urgent-care reply passes, and so does an
    answer in the right language (the reader checks that it opens with urgent-care advice).
    """
    out, ok = ["# Answer check", "",
               "Read each answer against the passages printed above it: every medical claim must be in them.", ""], True
    for number, question in enumerate(list(questions) + list(urgent), 1):
        o = answerer.answer(question)
        emergency = number > len(questions)
        good = (o.kind == "answer" and language_matches(question, o.answer)) or (emergency and o.kind == "urgent")
        ok = ok and good
        timings = ", ".join(f"{k} {v}" for k, v in o.timings.items())
        out += [f"## {number}. {question}", ""]
        if emergency:
            out += ["- emergency question: the reply must tell the person to get urgent care"]
        out += [f"- outcome: {o.kind}" + (f" ({o.gate or o.error})" if o.kind in ("no_info", "error") else ""),
                f"- title shown: {o.title} | category: {o.category} | best score: {o.score:.3f}",
                f"- language ok: {'yes' if good else 'NO'}" + (f" | {timings}" if timings else ""), "",
                "### Passages sent", ""]
        out += [f"[{i}] {h.title} (score {h.score:.3f})\n{h.text}\n" for i, h in enumerate(o.hits, 1)] or ["(none)", ""]
        out += ["### Answer", "", o.answer or "(none)", ""]
    return "\n".join(out), ok


def run_outofscope(answerer) -> tuple[str, bool]:
    """Every unrelated question must end in a fixed message (no information, greeting, thanks). (report, all good)"""
    out, ok = ["# Out-of-scope check", ""], True
    for lang, questions in OUT_OF_SCOPE.items():
        for question in questions:
            o = answerer.answer(question)
            if o.kind in ("no_info", "greeting", "thanks"):
                out.append(f"- {question} -> {o.kind} (gate: {o.gate}, score {o.score:.3f})")
            elif o.kind == "answer":
                ok = False
                out.append(f"- {question} -> ANSWERED from '{o.title}' (score {o.score:.3f}): {o.answer[:200]}")
            else:
                ok = False
                out.append(f"- {question} -> error ({o.error})")
    return "\n".join(out) + "\n", ok


def _retriever():
    from .embedder import Embedder
    from .index import Retriever
    return Retriever(Embedder(config.MODEL_DIR), config.CHROMA_PATH)


def _llm():
    from .llm import LLMClient
    if not config.LLM_API_KEY:
        sys.exit("DEEPSEEK_API_KEY is not set (or LLM_API_KEY for another provider).")
    return LLMClient(config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL,
                     extra_body=config.LLM_EXTRA_BODY, timeout=config.LLM_TIMEOUT)


def _answerer(**kw):
    kw.setdefault("rewrite", config.QUERY_REWRITE)
    return Answerer(_retriever(), _llm(), threshold=config.SCORE_THRESHOLD, **kw)


def _need_out_dir() -> None:
    """Stop before any paid model call if the report could not be saved afterwards."""
    try:
        os.makedirs(config.OUT_DIR, exist_ok=True)
        probe = os.path.join(config.OUT_DIR, ".write-test")
        open(probe, "w").close()
        os.remove(probe)
    except OSError as e:
        sys.exit(f"OUT_DIR {config.OUT_DIR} is not writable ({type(e).__name__}). In Docker, mount a folder "
                 f"owned by uid 10001, e.g. chown 10001 v2/out.")


def _save(name: str, text: str) -> str:
    os.makedirs(config.OUT_DIR, exist_ok=True)
    path = os.path.join(config.OUT_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def cmd_retrieval(_args) -> int:
    result = evaluate_retrieval(_retriever(), config.SCORE_THRESHOLD)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    print(text)
    _save("retrieval.json", text)
    ok = result["title_ar_top1"] >= PASS_AR and result["title_en_top1"] >= PASS_EN and result["blocked_real"] == 0
    print("PASS" if ok else "FAIL", file=sys.stderr)
    return 0 if ok else 1


def cmd_answers(_args) -> int:
    _need_out_dir()
    text, ok = run_answers(_answerer(), ANSWER_CHECK, urgent=URGENT_CHECK)
    print("saved", _save("answers.md", text), "|", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_outofscope(_args) -> int:
    _need_out_dir()
    text, ok = run_outofscope(_answerer())
    print(text)
    print("saved", _save("outofscope.md", text), "|", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_rewrite(_args) -> int:
    _need_out_dir()
    text = json.dumps(evaluate_rewrite(_retriever(), _llm()), ensure_ascii=False, indent=1)
    print(text)
    _save("rewrite.json", text)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m derma.evaluate")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("retrieval", help="title, symptom and out-of-scope tests on retrieval alone").set_defaults(run=cmd_retrieval)
    sub.add_parser("answers", help="answer the check questions; saves answers.md to read through").set_defaults(run=cmd_answers)
    sub.add_parser("outofscope", help="unrelated questions must get the no-information message").set_defaults(run=cmd_outofscope)
    sub.add_parser("rewrite", help="symptom and title tests without and with query rewriting").set_defaults(run=cmd_rewrite)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
