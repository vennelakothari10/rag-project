"""
rerank.py — Cross-encoder reranking

Responsibilities:
  - Accept a query + list of candidate chunks (from FAISS retrieval)
  - Score every (query, chunk) pair with a cross-encoder
  - Filter out chunks below a minimum relevance threshold
  - Return top-N chunks, ordered by descending relevance score

Design notes:
  - The cross-encoder is loaded once at module import time (singleton pattern).
    This avoids re-loading the ~90 MB model on every query in a long-running
    service, while keeping the module stateless from the caller's perspective.
  - Scores from ms-marco-MiniLM-L-6-v2 are raw logits (unbounded).  A threshold
    of 0.0 corresponds roughly to the decision boundary; raising it tightens
    precision at the cost of recall.  0.0 is a safe default; tune per corpus.
"""

from typing import Dict, List

from sentence_transformers import CrossEncoder

# ── Singleton model load ──────────────────────────────────────────────────────
_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_reranker: CrossEncoder | None = None


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        print(f"[rerank] Loading cross-encoder: {_RERANKER_MODEL}")
        _reranker = CrossEncoder(_RERANKER_MODEL)
    return _reranker


# ── Public API ────────────────────────────────────────────────────────────────

def rerank(
    query: str,
    chunks: List[Dict],
    top_n: int = 3,
    threshold: float = 0.0,   # raw logit threshold; ~0 is the relevance boundary
) -> List[Dict]:
    """
    Rerank *chunks* against *query* using the cross-encoder.

    Returns up to *top_n* chunks whose cross-encoder score ≥ *threshold*,
    ordered by descending score.  Each returned dict is the original chunk dict
    augmented with a `"rerank_score"` key for downstream transparency.

    Args:
        query:     The user question.
        chunks:    List of chunk dicts from FAISS retrieval.
                   Each must have at minimum a "content" key.
        top_n:     Maximum number of chunks to return.
        threshold: Minimum cross-encoder score to keep a chunk.

    Returns:
        Filtered, sorted list of chunk dicts (≤ top_n items).
    """
    if not chunks:
        return []

    reranker = _get_reranker()

    # Build (query, passage) pairs — one per candidate chunk
    pairs = [(query, chunk["content"]) for chunk in chunks]

    # predict() returns a numpy array of raw logit scores
    scores = reranker.predict(pairs)

    # Annotate each chunk with its rerank score
    scored = sorted(
        zip(scores.tolist(), chunks),
        key=lambda x: x[0],
        reverse=True,
    )

    results = []
    for score, chunk in scored:
        if score < threshold:
            break   # list is sorted; all subsequent scores will also be below
        enriched = {**chunk, "rerank_score": round(float(score), 4)}
        results.append(enriched)
        if len(results) == top_n:
            break

    return results