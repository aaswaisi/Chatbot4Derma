import os

import numpy as np
import pytest

from tests.conftest import needs_model

pytestmark = [pytest.mark.model, needs_model]


@pytest.fixture(scope="module")
def reference():
    data = np.load(os.path.join(os.path.dirname(__file__), "data", "e5_reference.npz"))
    return list(zip(data["kinds"].tolist(), data["texts"].tolist(), data["vectors"]))


def test_matches_pytorch_reference(embedder, reference):
    assert len(reference) == 12
    for kind, text, ref in reference:
        v = (embedder.embed_queries if kind == "query" else embedder.embed_passages)([text])[0]
        assert v.shape == (384,) and v.dtype == np.float32
        assert abs(np.linalg.norm(v) - 1) < 1e-4
        assert float(v @ ref) >= 0.999, text[:40]


def test_batch_equals_single_and_keeps_order(embedder):
    texts = ["short", "a much longer passage " * 40, "نص عربي قصير"]
    batch = embedder.embed_passages(texts, batch_size=2)
    for i, t in enumerate(texts):
        assert float(batch[i] @ embedder.embed_passages([t])[0]) >= 0.9999


def test_empty_list(embedder):
    assert embedder.embed_queries([]).shape == (0, 384)
