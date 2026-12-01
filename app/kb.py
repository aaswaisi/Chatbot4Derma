"""Knowledge base: the notebook's ChromaDB collection and rag_query, stored on disk.

The notebook keeps the collection in memory and re-embeds all 9,570 rows on every
start. Here the same collection is built once (see build_index.py) and reopened.
"""
import os

import chromadb

DATASET_PATH = os.environ.get("DATASET_PATH", "Dataset_Chatbot4Derma_Scraped_Articles.csv")
CHROMA_PATH = os.environ.get("CHROMA_PATH", "chroma")
COLLECTION_NAME = "derma_knowledge_base"


def get_client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def get_collection():
    return get_client().get_collection(COLLECTION_NAME)


def rag_query(collection, query, top_k=3):
    # The notebook also calls a SentenceTransformer embedder here and discards the
    # result; retrieval has always gone through the collection's own embedding
    # function (ChromaDB's built-in all-MiniLM-L6-v2), which is what runs below.
    return collection.query(query_texts=[query], n_results=top_k)
