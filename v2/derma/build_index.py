"""Build the passage index from the dataset. Usage: python -m derma.build_index"""
import time

from . import config
from .data import load_articles
from .embedder import Embedder
from .index import build_index


def main() -> None:
    t0 = time.time()
    articles = load_articles(config.DATASET_PATH)
    print(f"{len(articles)} articles "
          f"({sum(a.lang == 'ar' for a in articles)} Arabic, {sum(a.lang == 'en' for a in articles)} English)",
          flush=True)
    passages = build_index(articles, Embedder(config.MODEL_DIR), config.CHROMA_PATH)
    print(f"{passages} passages indexed in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
