from derma.chunking import split_passages
from derma.data import Article
from derma.index import Hit, Retriever, build_index, top_articles

ARTS = [
    Article(0, "Scabies", "Infestations", "A", "en", "Scabies is an itchy mite infestation. " * 30),
    Article(1, "الجرب", "الإصابات", "A", "ar", "الجرب مرض جلدي يسبب الحكة. " * 30),
]


def hit(article, score=0.5, passage=0):
    return Hit(score, f"T{article}", "C", "en", article, passage, "text")


def test_build_and_search(tmp_path, fake):
    n = build_index(ARTS, fake, str(tmp_path))
    assert n == sum(len(split_passages(a.content)) for a in ARTS)
    hits = Retriever(fake, str(tmp_path)).search(["Scabies\nScabies is an itchy mite infestation."], k=5)[0]
    assert hits[0].title == "Scabies" and hits[0].category == "Infestations" and hits[0].article == 0
    assert hits[0].lang == "en" and hits[0].score > 0.5
    assert hits == sorted(hits, key=lambda h: -h.score)
    assert not hits[0].text.startswith("Scabies\n") and hits[0].text.startswith("Scabies is an itchy")


def test_rebuild_replaces(tmp_path, fake):
    first = build_index(ARTS, fake, str(tmp_path))
    second = build_index(ARTS[:1], fake, str(tmp_path))
    assert second < first
    hits = Retriever(fake, str(tmp_path)).search(["الجرب مرض جلدي"], k=50)[0]
    assert len(hits) == second and {h.article for h in hits} == {0}


def test_titles(tmp_path, fake):
    build_index(ARTS, fake, str(tmp_path))
    assert Retriever(fake, str(tmp_path)).titles() == [(0, "Scabies", "en"), (1, "الجرب", "ar")]


def test_top_articles():
    hits = [hit(3, 0.9), hit(3, 0.8, 1), hit(7, 0.7), hit(3, 0.6, 2), hit(9, 0.5)]
    assert [h.article for h in top_articles(hits, 2)] == [3, 7]
    assert [h.score for h in top_articles(hits, 5)] == [0.9, 0.7, 0.5]


def test_search_many_queries_keeps_order(tmp_path, fake):
    build_index(ARTS, fake, str(tmp_path))
    en, ar = Retriever(fake, str(tmp_path)).search(["itchy mite infestation", "مرض جلدي يسبب الحكة"], k=3)
    assert en[0].title == "Scabies" and ar[0].title == "الجرب"


def test_search_no_queries(tmp_path, fake):
    build_index(ARTS, fake, str(tmp_path))
    assert Retriever(fake, str(tmp_path)).search([]) == []


def test_passage_text(tmp_path, fake):
    build_index(ARTS, fake, str(tmp_path))
    retriever = Retriever(fake, str(tmp_path))
    parts = split_passages(ARTS[0].content)
    assert retriever.passage_text(0, 1) == parts[1] and retriever.passage_text(0, 0) == parts[0]
    assert retriever.passage_text(0, len(parts)) is None and retriever.passage_text(99, 0) is None
