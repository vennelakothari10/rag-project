# debug.py — shows exactly what the retriever sees for any query
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"
INDEX_PATH = "data/faiss.index"
META_PATH = "data/meta.json"

model = SentenceTransformer(EMBED_MODEL)
model.eval()
index = faiss.read_index(INDEX_PATH)
with open(META_PATH) as f:
    meta = json.load(f)

query = "How do I prepare for AI engineering interviews?"

q_emb = model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
scores, indices = index.search(q_emb, 10)

print(f"\nQuery: {query}")
print(f"{'='*60}")
print(f"{'Rank':<5} {'Score':<8} {'Source':<25} {'Content preview'}")
print(f"{'-'*60}")
for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
    chunk = meta[idx]
    preview = chunk['content'][:100].replace('\n', ' ')
    print(f"{rank:<5} {score:<8.4f} {chunk['source']:<25} {preview}...")