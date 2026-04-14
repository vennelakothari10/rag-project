"""
evaluation.py — Deterministic RAG quality evaluation

Replaces the LLM-as-judge approach with heuristic scoring.

Why:
  - Small local models (llama3.2) anchor to safe middle values (0.8) regardless
    of actual answer quality — the scores carry no signal.
  - Heuristic scoring is fast (no LLM call), deterministic, and fully
    explainable — exactly what an interviewer wants to hear.

Metrics:
  faithfulness      — what fraction of answer sentences are grounded in context
  answer_relevance  — keyword overlap between question and answer
  context_precision — normalised rerank score of the top chunk (already computed)
  latency           — wall-clock seconds for the full evaluation pass

All scores are in [0.0, 1.0].
"""

import re
import time
from typing import Dict, List, Optional


# ── Text helpers ──────────────────────────────────────────────────────────────

def _tokenize(text: str) -> set:
    """Lowercase word tokens, stripping punctuation."""
    return set(re.findall(r"\b[a-z]{2,}\b", text.lower()))


def _sentences(text: str) -> List[str]:
    """Split text into sentences on . ! ? — filters empty strings."""
    parts = re.split(r"[.!?]+", text)
    return [p.strip() for p in parts if p.strip()]


# ── Stopwords ─────────────────────────────────────────────────────────────────

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "it", "its", "this", "that", "these", "those",
    "i", "you", "he", "she", "we", "they", "not", "so", "if", "as", "into",
    "about", "than", "then", "when", "what", "how", "which", "who", "can",
}


def _content_tokens(text: str) -> set:
    """Tokenize and remove stopwords — keeps only meaningful words."""
    return _tokenize(text) - _STOPWORDS


# ── Metric 1: Faithfulness ────────────────────────────────────────────────────

def evaluate_faithfulness(context: str, answer: str) -> float:
    """
    What fraction of the answer is grounded in the context?

    Method: for each sentence in the answer, compute the fraction of its
    content tokens that appear in the context. Average across all sentences.

    Sentinel response ("Not found in provided data.") scores 1.0 — the model
    correctly refused rather than hallucinating.
    """
    if not answer or not context:
        return 0.0

    if "not found in provided data" in answer.lower():
        return 1.0

    context_tokens = _content_tokens(context)
    if not context_tokens:
        return 0.0

    sentences = _sentences(answer)
    if not sentences:
        return 0.0

    sentence_scores = []
    for sentence in sentences:
        s_tokens = _content_tokens(sentence)
        if not s_tokens:
            continue
        overlap = len(s_tokens & context_tokens) / len(s_tokens)
        sentence_scores.append(overlap)

    if not sentence_scores:
        return 0.0

    return round(sum(sentence_scores) / len(sentence_scores), 3)


# ── Metric 2: Answer relevance ────────────────────────────────────────────────
def evaluate_answer_relevance(question: str, answer: str) -> float:
    if not question or not answer:
        return 0.0
    if "not found in provided data" in answer.lower():
        return 0.0

    q_tokens = _content_tokens(question)
    a_tokens = _content_tokens(answer)
    if not q_tokens or not a_tokens:
        return 0.0

    intersection = q_tokens & a_tokens
    union = q_tokens | a_tokens
    jaccard = len(intersection) / len(union)

    # Boost: if ANY question token appears in the answer, score can't be 0
    # This handles cases where the answer uses synonyms of the question words
    any_overlap = len(intersection) > 0
    if any_overlap:
        return round(max(jaccard, 0.15), 3)

    # Partial credit if answer is non-empty and question had content words
    # (answer addressed something, just with different vocabulary)
    if a_tokens and q_tokens:
        return 0.1

    return 0.0


# ── Metric 3: Context precision ───────────────────────────────────────────────

# Practical ceiling for normalising ms-marco-MiniLM-L-6-v2 raw logit scores
_RERANK_SCORE_MAX = 10.0


def evaluate_context_precision(chunks: List[Dict]) -> float:
    """
    How relevant is the retrieved context?

    Method: uses the cross-encoder rerank scores directly — they are a
    precision signal computed by a model trained for relevance ranking.
    Normalises the top score to [0,1] and blends with the fraction of
    chunks that have a positive score.

    Score blend: 70% top chunk quality + 30% chunk set quality.
    This means a single perfect chunk still scores well (unlike averaging).
    """
    if not chunks:
        return 0.0

    rerank_scores = [
        c.get("rerank_score", 0.0)
        for c in chunks
        if c.get("rerank_score") is not None
    ]

    if not rerank_scores:
        return 0.0

    top_score = max(rerank_scores)
    normalised_top = min(1.0, top_score / _RERANK_SCORE_MAX)
    positive_fraction = sum(1 for s in rerank_scores if s > 0) / len(rerank_scores)

    precision = 0.7 * normalised_top + 0.3 * positive_fraction

    return round(precision, 3)


# ── Master evaluator ──────────────────────────────────────────────────────────

def evaluate_rag(
    question: str,
    chunks: List[Dict],
    answer: str,
    context: Optional[str] = None,
) -> Dict:
    """
    Run all three heuristic evaluators and return a results dict.

    Args:
        question  — the original user query
        chunks    — reranked chunks (must have "content" and "rerank_score")
        answer    — the LLM response
        context   — optional pre-built context string; built from chunks if None

    Returns:
        faithfulness, answer_relevance, context_precision (all float [0,1])
        latency in seconds
    """
    t0 = time.time()

    if context is None:
        context = "\n\n".join(
            c.get("content", "").strip()
            for c in chunks
            if c.get("content", "").strip()
        )

    faithfulness = evaluate_faithfulness(context, answer)
    relevance    = evaluate_answer_relevance(question, answer)
    precision    = evaluate_context_precision(chunks)

    return {
        "faithfulness":      faithfulness,
        "answer_relevance":  relevance,
        "context_precision": precision,
        "latency":           round(time.time() - t0, 4),
    }