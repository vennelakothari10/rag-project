"""
search.py — Main RAG pipeline

Pipeline order (strict):
  1. Query rewriting          (LLM expands query into 3 alternative phrasings)
  2. FAISS retrieval × N      (one search per query variant)
  3. Candidate deduplication  (merge results, remove duplicates by chunk id)
  4. Similarity score filter  (drop vectors below cosine threshold)
  5. Cross-encoder reranking  (precision — picks top_n=3)
  6. Confidence scoring       (HIGH / LOW / NO_CONTEXT verdict)
  7. Context building         (dedup + sentence-aware truncation)
  8. LLM answer generation    (grounded, temperature=0)
  9. Evaluation               (faithfulness / relevance / precision)
 10. Trace logging            (full pipeline trace → data/logs/traces.jsonl)
"""

import json
import os

# ── Thread control (must be set before numpy/faiss imports) ───────────────────
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from rerank import rerank
from llm import generate_answer, NO_ANSWER_SENTINEL
from evaluation import evaluate_rag
from logger import RAGLogger
from query_rewriter import rewrite_query, deduplicate_chunks

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL          = "all-MiniLM-L6-v2"
INDEX_PATH           = "data/faiss.index"
META_PATH            = "data/meta.json"

RETRIEVAL_K          = 10    # per query variant (10 × up to 4 queries = 40 candidates)
SIMILARITY_THRESHOLD = 0.30  # cosine floor for FAISS results
RERANK_TOP_N         = 3     # cross-encoder keeps this many
RERANK_THRESHOLD     = 0.5   # cross-encoder score floor
MAX_CONTEXT_CHARS    = 3000  # hard cap on context fed to LLM
HIGH_SCORE_FLOOR     = 2.0   # rerank score floor for HIGH confidence verdict

# ── Singletons ────────────────────────────────────────────────────────────────
print("[search] Loading embedding model...")
_embed_model = SentenceTransformer(EMBED_MODEL)
_embed_model.eval()

print("[search] Loading FAISS index...")
_index = faiss.read_index(INDEX_PATH)

with open(META_PATH, "r", encoding="utf-8") as _f:
    _meta: list = json.load(_f)

_logger = RAGLogger()

print(f"[search] Ready — {_index.ntotal} vectors indexed.\n")


# ── Step 2: FAISS retrieval (single query) ────────────────────────────────────

def _retrieve_single(query: str, k: int) -> list:
    """
    Encode *query* and return up to *k* chunks above SIMILARITY_THRESHOLD.
    Internal — called once per query variant.
    """
    q_emb = _embed_model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    scores, indices = _index.search(q_emb, k)

    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        if float(score) < SIMILARITY_THRESHOLD:
            continue
        chunk = dict(_meta[idx])
        chunk["retrieval_score"] = round(float(score), 4)
        candidates.append(chunk)

    return candidates


def retrieve(queries: list, k: int = RETRIEVAL_K) -> list:
    """
    Run FAISS retrieval for every query in *queries*, merge, and deduplicate.

    When query rewriting is active, *queries* contains the original question
    plus up to 3 rewrites.  Running a separate FAISS search for each variant
    maximises vocabulary coverage — the reranker then picks the best chunks
    from the combined pool regardless of which variant retrieved them.

    Returns a flat deduplicated list of chunk dicts.
    """
    all_results = [_retrieve_single(q, k) for q in queries]
    merged = deduplicate_chunks(all_results)
    return merged


# ── Step 6: Confidence scoring ────────────────────────────────────────────────

def score_confidence(ranked_chunks: list) -> tuple:
    if not ranked_chunks:
        return "NO_CONTEXT", "No chunks survived retrieval or reranking"

    top_score = ranked_chunks[0].get("rerank_score", 0.0)

    if top_score >= HIGH_SCORE_FLOOR:
        return "HIGH", f"Top chunk rerank score {top_score:.2f} >= threshold {HIGH_SCORE_FLOOR}"

    return "LOW", (
        f"Top chunk rerank score {top_score:.2f} is below HIGH threshold {HIGH_SCORE_FLOOR} "
        "— answer may be incomplete or uncertain"
    )


# ── Step 7: Context building ──────────────────────────────────────────────────

def build_context(chunks: list, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    seen = set()
    parts = []
    total_chars = 0

    for chunk in chunks:
        content = chunk.get("content", "").strip()
        if not content or content in seen:
            continue
        seen.add(content)

        remaining = max_chars - total_chars
        if len(content) > remaining:
            cut = content[:remaining].rfind(".")
            content = content[: cut + 1] if cut > 0 else content[:remaining]

        if not content:
            continue

        parts.append(content)
        total_chars += len(content)

        if total_chars >= max_chars:
            break

    return "\n\n".join(parts)


# ── Full pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(query: str, evaluate: bool = True) -> dict:
    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print("=" * 60)

    # ── 1: Query rewriting ────────────────────────────────────────────────────
    print("\n[1/6] Rewriting query...")
    queries = rewrite_query(query)
    print(f"      {len(queries)} query variant(s) will be searched")

    # ── 2 + 3 + 4: Retrieve all variants, merge, filter ──────────────────────
    print(f"\n[2/6] Retrieving candidates (k={RETRIEVAL_K} per variant)...")
    candidates = retrieve(queries, k=RETRIEVAL_K)
    print(f"      {len(candidates)} unique candidates after merge + similarity filter "
          f"(threshold={SIMILARITY_THRESHOLD})")

    # ── 5: Rerank ─────────────────────────────────────────────────────────────
    print(f"\n[3/6] Reranking with cross-encoder (top_n={RERANK_TOP_N})...")
    ranked_chunks = rerank(
        query,                   # always rerank against the ORIGINAL query
        candidates,
        top_n=RERANK_TOP_N,
        threshold=RERANK_THRESHOLD,
    ) if candidates else []
    print(f"      {len(ranked_chunks)} chunks kept after rerank filter.")

    # ── 6: Confidence scoring ─────────────────────────────────────────────────
    confidence, confidence_reason = score_confidence(ranked_chunks)
    conf_icon = {"HIGH": "🟢", "LOW": "🟡", "NO_CONTEXT": "🔴"}.get(confidence, "⚪")
    print(f"\n[4/6] Confidence: {conf_icon} {confidence}")
    print(f"      Reason: {confidence_reason}")

    # Hard stop on NO_CONTEXT
    if confidence == "NO_CONTEXT":
        trace = RAGLogger.build_trace(
            query=query,
            faiss_candidates=candidates,
            ranked_chunks=[],
            rerank_threshold=RERANK_THRESHOLD,
            context_length=0,
            answer=NO_ANSWER_SENTINEL,
            confidence=confidence,
            confidence_reason=confidence_reason,
            eval_scores=None,
        )
        _logger.log(trace)
        RAGLogger.print_summary(trace)
        return {
            "query":             query,
            "answer":            NO_ANSWER_SENTINEL,
            "confidence":        confidence,
            "confidence_reason": confidence_reason,
            "chunks":            [],
            "scores":            None,
            "queries_used":      queries,
        }

    # ── 7: Build context ──────────────────────────────────────────────────────
    print(f"\n[5/6] Building context (max {MAX_CONTEXT_CHARS} chars)...")
    context = build_context(ranked_chunks, max_chars=MAX_CONTEXT_CHARS)
    print(f"      Context length: {len(context)} chars")

    # ── 8: LLM ────────────────────────────────────────────────────────────────
    print("\n[6/6] Generating answer via LLM...")
    answer = generate_answer(query, context)

    if answer == NO_ANSWER_SENTINEL and confidence == "HIGH":
        confidence = "LOW"
        confidence_reason = (
            "LLM returned sentinel despite high-scoring chunk — "
            "context may not contain an explicit answer"
        )

    # ── 9: Evaluate ───────────────────────────────────────────────────────────
    eval_scores = None
    if evaluate:
        print("\n[eval] Running evaluation...")
        eval_scores = evaluate_rag(query, ranked_chunks, answer, context=context)

    # ── 10: Log ───────────────────────────────────────────────────────────────
    trace = RAGLogger.build_trace(
        query=query,
        faiss_candidates=candidates,
        ranked_chunks=ranked_chunks,
        rerank_threshold=RERANK_THRESHOLD,
        context_length=len(context),
        answer=answer,
        confidence=confidence,
        confidence_reason=confidence_reason,
        eval_scores=eval_scores,
    )
    # Store the rewritten queries in the trace too
    trace["queries_used"] = queries
    _logger.log(trace)
    RAGLogger.print_summary(trace)

    return {
        "query":             query,
        "answer":            answer,
        "confidence":        confidence,
        "confidence_reason": confidence_reason,
        "chunks":            ranked_chunks,
        "scores":            eval_scores,
        "queries_used":      queries,
    }


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    query = input("Ask a question: ").strip()
    if not query:
        query = "How do I prepare for AI engineering interviews?"

    result = run_pipeline(query, evaluate=True)

    conf = result["confidence"]
    conf_icon = {"HIGH": "🟢", "LOW": "🟡", "NO_CONTEXT": "🔴"}.get(conf, "⚪")

    print("\n" + "=" * 60)
    print(f"✅ FINAL ANSWER  {conf_icon} {conf}")
    print("=" * 60)
    print(result["answer"])

    if result["scores"]:
        print("\n📊 EVALUATION SCORES:")
        for metric, value in result["scores"].items():
            print(f"   {metric:<22} {value}")

    print(f"\n🔍 Queries searched:")
    for i, q in enumerate(result.get("queries_used", [])):
        label = "original" if i == 0 else f"rewrite {i}"
        print(f"   [{label}] {q}")

    print(f"\n📁 Trace saved → data/logs/traces.jsonl")