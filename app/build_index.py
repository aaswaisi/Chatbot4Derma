"""Build the knowledge base: the notebook's dataset load and ChromaDB population.

Same rows, ids, metadata and vectors as the notebook. The one difference is speed:
the 9,570 rows hold only ~850 distinct articles, so each distinct text is embedded
once and its vector reused for the repeats instead of being recomputed.
"""
import time

import pandas as pd
from chromadb.utils import embedding_functions

from app.kb import COLLECTION_NAME, DATASET_PATH, get_client

BATCH_SIZE = 500


def main():
    raw_df = pd.read_csv(DATASET_PATH, encoding="windows-1256").dropna(subset=["Title", "Content"])
    print(raw_df.count(), flush=True)

    client = get_client()
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    embed = embedding_functions.DefaultEmbeddingFunction()  # all-MiniLM-L6-v2, as in the notebook
    vectors = {}
    started = time.time()
    for content in raw_df["Content"].unique():
        vectors[content] = embed([content])[0]
        if len(vectors) % 100 == 0:
            print(f"embedded {len(vectors)} distinct articles in {time.time() - started:.0f}s", flush=True)
    print(f"embedded {len(vectors)} distinct articles in {time.time() - started:.0f}s", flush=True)

    # Same order and ids as the notebook, written in batches rather than row by row.
    started = time.time()
    for begin in range(0, len(raw_df), BATCH_SIZE):
        batch = raw_df.iloc[begin:begin + BATCH_SIZE]
        collection.add(
            documents=batch["Content"].tolist(),
            ids=[f"doc_{idx}" for idx in batch.index],
            metadatas=[
                {"title": title, "author": author, "category": category}
                for title, author, category in zip(batch["Title"], batch["Author"], batch["Categories"])
            ],
            embeddings=[vectors[content] for content in batch["Content"]],
        )
    print(f"stored {collection.count()} rows in {time.time() - started:.0f}s", flush=True)
    print("✅ ChromaDB successfully populated with source-aware dermatology knowledge base")


if __name__ == "__main__":
    main()
