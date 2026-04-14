"""
loader.py — Document ingestion and chunking

Responsibilities:
  - Read raw .txt files from disk
  - Chunk text with overlap to preserve sentence context
  - Return structured list of chunk dicts for downstream indexing
"""

import os
import re
from typing import List, Dict

DATA_PATH = "data/raw"

FILES = [
    "ai_concepts.txt",
    "career_advice.txt",
    "interview_prep.txt",
]

# ── Chunking config ───────────────────────────────────────────────────────────
CHUNK_SIZE = 200        # words per chunk
CHUNK_OVERLAP = 40      # words of overlap between consecutive chunks
MIN_CHUNK_WORDS = 20    # discard chunks shorter than this (e.g. trailing stubs)


def _read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _clean_text(text: str) -> str:
    """Normalise whitespace and remove non-printable characters."""
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _chunk_words(words: List[str], size: int, overlap: int) -> List[List[str]]:
    """
    Sliding-window word chunker with overlap.

    Example (size=5, overlap=2):
      [w0 w1 w2 w3 w4]  [w3 w4 w5 w6 w7]  ...
    This keeps sentence context intact across chunk boundaries.
    """
    chunks = []
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        chunk = words[start : start + size]
        if len(chunk) >= MIN_CHUNK_WORDS:
            chunks.append(chunk)
    return chunks


def load_dataset() -> List[Dict]:
    """
    Returns a list of dicts:
      {
        "id":      int,
        "source":  str,   # filename
        "content": str,   # chunk text
      }
    """
    dataset: List[Dict] = []
    doc_id = 0

    for filename in FILES:
        full_path = os.path.join(DATA_PATH, filename)

        if not os.path.exists(full_path):
            print(f"[loader] WARNING: file not found — {full_path}")
            continue

        raw = _read_file(full_path)
        text = _clean_text(raw)
        words = text.split()

        if not words:
            print(f"[loader] WARNING: empty file — {filename}")
            continue

        word_chunks = _chunk_words(words, CHUNK_SIZE, CHUNK_OVERLAP)

        for wc in word_chunks:
            dataset.append(
                {
                    "id": doc_id,
                    "source": filename,
                    "content": " ".join(wc),
                }
            )
            doc_id += 1

    return dataset


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    data = load_dataset()
    print(f"Total chunks: {len(data)}")
    if data:
        print("First chunk:\n", data[0])
        print("\nSecond chunk (overlap check):\n", data[1])