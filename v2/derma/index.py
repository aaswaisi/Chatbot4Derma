"""The passage index: a persistent ChromaDB collection with our own vectors."""
from dataclasses import dataclass

import chromadb

from . import config
from .chunking import split_passages

_BATCH = 500


@dataclass(frozen=True)
class Hit:
    score: float        # cosine similarity
    title: str
    category: str
    lang: str
    article: int
    passage: int
    text: str           # the passage, without its title


def _client(chroma_path: str):
    return chromadb.PersistentClient(path=chroma_path)


def build_index(articles, embedder, chroma_path: str) -> int:
    """(Re)build the collection from the articles. Returns the passage count."""
    ids, docs, metas, inputs = [], [], [], []
    for a in articles:
        for p, text in enumerate(split_passages(a.content)):
            ids.append(f"a{a.number}_p{p}")
            docs.append(text)
            inputs.append(f"{a.title}\n{text}")
            metas.append({"title": a.title, "category": a.category, "author": a.author, "lang": a.lang,
                          "article": a.number, "passage": p})
    vectors = embedder.embed_passages(inputs)

    client = _client(chroma_path)
    if config.COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION_NAME)
    collection = client.create_collection(config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"},
                                          embedding_function=None)
    for i in range(0, len(ids), _BATCH):
        collection.add(ids=ids[i:i + _BATCH], documents=docs[i:i + _BATCH], metadatas=metas[i:i + _BATCH],
                       embeddings=vectors[i:i + _BATCH])
    return len(ids)


class Retriever:
    def __init__(self, embedder, chroma_path: str):
        self._embedder = embedder
        self._collection = _client(chroma_path).get_collection(config.COLLECTION_NAME, embedding_function=None)
        self._count = self._collection.count()

    def search(self, queries: list[str], k: int = config.FETCH_K) -> list[list[Hit]]:
        """The k closest passages for each query, best first."""
        if not queries:
            return []
        res = self._collection.query(query_embeddings=self._embedder.embed_queries(queries),
                                     n_results=min(k, self._count),
                                     include=["documents", "metadatas", "distances"])
        return [
            [Hit(1.0 - float(dist), m["title"], m["category"], m["lang"], int(m["article"]), int(m["passage"]), doc)
             for doc, m, dist in zip(docs, metas, dists)]
            for docs, metas, dists in zip(res["documents"], res["metadatas"], res["distances"])
        ]

    def passage_text(self, article: int, passage: int) -> str | None:
        """The text of one passage of an article, or None past the article's end."""
        docs = self._collection.get(ids=[f"a{article}_p{passage}"], include=["documents"])["documents"]
        return docs[0] if docs else None

    def titles(self) -> list[tuple[int, str, str]]:
        """(article number, title, language) for every article in the index."""
        metas = self._collection.get(include=["metadatas"])["metadatas"]
        return sorted({(int(m["article"]), m["title"], m["lang"]) for m in metas})


def top_articles(hits: list[Hit], n: int) -> list[Hit]:
    """The best hit of each distinct article, in order, at most n."""
    seen, out = set(), []
    for h in hits:
        if h.article not in seen:
            seen.add(h.article)
            out.append(h)
            if len(out) == n:
                break
    return out


def merge_hits(a: list[Hit], b: list[Hit]) -> list[Hit]:
    """Both result lists as one: each passage once, with its higher score, best first."""
    best = {}
    for h in list(a) + list(b):
        key = (h.article, h.passage)
        if key not in best or h.score > best[key].score:
            best[key] = h
    return sorted(best.values(), key=lambda h: -h.score)

