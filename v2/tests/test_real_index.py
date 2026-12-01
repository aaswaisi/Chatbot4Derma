"""Checks against the real model and the real index (skipped when they are not built)."""
import os

import pytest

from derma import config
from derma.answer import Answerer
from tests.conftest import HAVE_MODEL

HAVE_INDEX = os.path.exists(os.path.join(config.CHROMA_PATH, "chroma.sqlite3"))
pytestmark = [pytest.mark.index, pytest.mark.skipif(not (HAVE_MODEL and HAVE_INDEX), reason="model or index not built")]


@pytest.fixture(scope="module")
def answerer(embedder):
    from derma.index import Retriever
    return Answerer(Retriever(embedder, config.CHROMA_PATH), None, threshold=config.SCORE_THRESHOLD)


@pytest.mark.parametrize("question, accepted", [
    ("اخبرني عن psoriasis", {"Psoriasis", "صدفية"}),
    ("ما هو scabies؟", {"Scabies", "الجرب"}),
    ("ما هو علاج acne", {"Acne", "حَبُّ الشّبَاب"}),
    ("اخبرني عن مرض الجرب", {"الجرب"}),
    ("What is scabies and how is it treated?", {"Scabies"}),
])
def test_right_article_is_among_the_passages_sent(answerer, question, accepted):
    sent = answerer.search(question, {})[:config.CONTEXT_PASSAGES]
    assert any(h.title in accepted for h in sent), [h.title for h in sent]


def test_index_has_no_fragments_or_advert_script():
    import chromadb
    collection = chromadb.PersistentClient(path=config.CHROMA_PATH).get_collection(config.COLLECTION_NAME,
                                                                                   embedding_function=None)
    got = collection.get(include=["documents", "metadatas"])
    passages_of = {}
    for m in got["metadatas"]:
        passages_of[m["article"]] = passages_of.get(m["article"], 0) + 1
    short = [(m["title"], d) for d, m in zip(got["documents"], got["metadatas"])
             if len(d) < config.MIN_PASSAGE_CHARS and passages_of[m["article"]] > 1]
    assert short == []
    assert not [m["title"] for d, m in zip(got["documents"], got["metadatas"]) if "ldAdInit" in d or "lockerdome" in d]


def test_test_sets_name_real_articles(embedder):
    from derma.evalsets import COLLOQUIAL, SYMPTOMS
    from derma.index import Retriever
    known = {title for _, title, _ in Retriever(embedder, config.CHROMA_PATH).titles()}
    unknown = sorted({t for _, accepted in SYMPTOMS + COLLOQUIAL for t in accepted} - known)
    assert unknown == []
