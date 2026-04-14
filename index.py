"""
index.py — FAISS index builder

Responsibilities:
  - Load chunked dataset via loader.py
  - Encode all chunks with the embedding model
  - Build a normalised FAISS IndexFlatIP index (cosine similarity via inner
    product on unit vectors)
  - Persist index + metadata to disk

Run once (or whenever the corpus changes):
  python index.py
"""

import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from loader import load_dataset

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"
INDEX_PATH = "data/faiss.index"
META_PATH = "data/meta.json"
BATCH_SIZE = 64          # encode in batches to keep memory stable


def build_index() -> None:
    os.makedirs("data", exist_ok=True)

    print("[index] Loading dataset...")
    data = load_dataset()
    if not data:
        raise RuntimeError("Dataset is empty — check data/raw/ directory.")

    print(f"[index] {len(data)} chunks loaded.")

    print("[index] Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL)
    model.eval()

    texts = [d["content"] for d in data]

    print("[index] Encoding chunks...")
    # normalize_embeddings=True → unit vectors → IndexFlatIP == cosine similarity
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")

    dimension = embeddings.shape[1]
    print(f"[index] Embedding dimension: {dimension}")

    # ── Build FAISS index ─────────────────────────────────────────────────────
    # IndexFlatIP: exact inner-product search on normalised vectors = cosine sim.
    # No approximation, no quantisation loss — correct for small-to-medium corpora.
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    print(f"[index] FAISS index contains {index.ntotal} vectors.")

    # ── Persist ───────────────────────────────────────────────────────────────
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"[index] Saved → {INDEX_PATH}  |  {META_PATH}")
    print("[index] ✅ Done.")


if __name__ == "__main__":
    build_index()