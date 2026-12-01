"""multilingual-e5-small on ONNX Runtime: mean pooling, L2-normalised vectors."""
import os

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from . import config

DIM = 384


class Embedder:
    def __init__(self, model_dir: str, threads: int | None = None):
        self._tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self._tok.enable_truncation(max_length=config.MAX_TOKENS)
        self._tok.enable_padding(pad_id=self._tok.token_to_id("<pad>"), pad_token="<pad>")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self._session = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(["query: " + t for t in texts], batch_size=32)

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        return self._embed(["passage: " + t for t in texts], batch_size=batch_size)

    def _embed(self, texts: list[str], batch_size: int) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))    # similar lengths share a batch
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            out[rows] = self._run([texts[i] for i in rows])
        return out

    def _run(self, batch: list[str]) -> np.ndarray:
        enc = self._tok.encode_batch(batch)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self._session.run(None, feed)[0]                          # (batch, tokens, DIM)
        m = mask[:, :, None].astype(np.float32)
        pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(np.float32)
