"""One-off: PyTorch reference vectors for the embedder's parity test.

Run with an environment that has sentence-transformers and torch:
    python tools/make_reference.py tests/data/e5_reference.npz
"""
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

LONG_EN = ("Scabies is a very itchy rash caused by a tiny mite that burrows into the skin. " * 40).strip()
ITEMS = [
    ("query", "What is scabies and how is it treated?"),
    ("query", "My child has honey-coloured crusts around the mouth"),
    ("query", "How do I identify fungal skin infection?"),
    ("query", "اخبرني عن مرض الجرب"),
    ("query", "ما هو علاج الصدفية؟"),
    ("query", "أعاني من حكة شديدة بين الأصابع تزداد في الليل"),
    ("passage", "Acne\nAcne is a common skin condition that causes spots and pimples on the face, back and chest."),
    ("passage", "Impetigo\nImpetigo is a contagious bacterial skin infection with honey-coloured crusts."),
    ("passage", "Scabies\n" + LONG_EN),
    ("passage", "الجرب\nالجرب مرض جلدي معدٍ يسبب حكة شديدة تزداد في الليل."),
    ("passage", "البهاق\nالبهاق حالة جلدية تفقد فيها مناطق من الجلد لونها الطبيعي."),
    ("passage", "صدفية\nالصدفية مرض جلدي مزمن يسبب بقعاً حمراء سميكة عليها قشور فضية."),
]

model = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu")
model.max_seq_length = 256
texts = [("query: " if kind == "query" else "passage: ") + text for kind, text in ITEMS]
vectors = model.encode(texts, batch_size=4, normalize_embeddings=True, show_progress_bar=False)
np.savez(sys.argv[1], kinds=np.array([k for k, _ in ITEMS]), texts=np.array([t for _, t in ITEMS]),
         vectors=vectors.astype(np.float32))
print("saved", vectors.shape, "to", sys.argv[1])
