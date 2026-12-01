import hashlib
import os
import re

import numpy as np
import pytest

from derma import config

HAVE_MODEL = os.path.exists(os.path.join(config.MODEL_DIR, "model.onnx"))
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason="model files missing: run python -m derma.fetch_model model")


@pytest.fixture(scope="session")
def embedder():
    from derma.embedder import Embedder
    return Embedder(config.MODEL_DIR)


class FakeEmbedder:
    """Deterministic stand-in: a normalised bag-of-words hash into 384 dims."""

    def _one(self, text):
        v = np.zeros(384, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def _many(self, texts):
        return np.array([self._one(t) for t in texts], dtype=np.float32).reshape(len(texts), 384)

    def embed_queries(self, texts):
        return self._many(texts)

    def embed_passages(self, texts, batch_size=16):
        return self._many(texts)


@pytest.fixture
def fake():
    return FakeEmbedder()
