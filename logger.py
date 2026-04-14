"""
logger.py — Structured trace logging for the RAG pipeline

Every query produces one JSON trace entry written to data/logs/traces.jsonl
(one JSON object per line — easy to grep, parse, and analyse).

What gets logged per query:
  - timestamp + query
  - every FAISS candidate (id, source, retrieval_score)
  - reranker decision for each candidate (score, kept/dropped, drop reason)
  - final chunks selected (with both scores)
  - confidence verdict (HIGH / LOW / NO_CONTEXT)
  - context length fed to LLM
  - final answer
  - evaluation scores (faithfulness, answer_relevance, context_precision, latency)

Why JSONL (one JSON per line)?
  - grep-able: grep "confidence.*LOW" data/logs/traces.jsonl
  - parseable: pd.read_json("traces.jsonl", lines=True) in a notebook
  - appendable: no need to rewrite the whole file on each query
  - interview-ready: shows you understand production logging conventions

Usage:
    from logger import RAGLogger
    logger = RAGLogger()                  # one instance per process
    logger.log(trace_dict)                # call at end of run_pipeline()
    logger.print_summary(trace_dict)      # pretty-print to terminal
"""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


LOG_DIR = "data/logs"
LOG_FILE = os.path.join(LOG_DIR, "traces.jsonl")


class RAGLogger:
    """
    Lightweight structured logger for RAG pipeline traces.

    Thread-safety: file writes use append mode — safe for single-process use.
    For multi-process deployments, swap the open() call for a proper log handler.
    """

    def __init__(self, log_path: str = LOG_FILE) -> None:
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # ── Core write ────────────────────────────────────────────────────────────

    def log(self, trace: Dict[str, Any]) -> None:
        """Append one trace dict as a single JSON line to the log file."""
        trace["logged_at"] = datetime.now(timezone.utc).isoformat()
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")

    # ── Trace builder ─────────────────────────────────────────────────────────

    @staticmethod
    def build_trace(
        query: str,
        faiss_candidates: List[Dict],
        ranked_chunks: List[Dict],
        rerank_threshold: float,
        context_length: int,
        answer: str,
        confidence: str,
        confidence_reason: str,
        eval_scores: Optional[Dict],
    ) -> Dict[str, Any]:
        """
        Assemble the full trace dict from pipeline artefacts.

        Args:
            query             — the original user question
            faiss_candidates  — raw FAISS results (before reranking)
            ranked_chunks     — chunks kept after reranking
            rerank_threshold  — the score floor used for filtering
            context_length    — chars fed to LLM
            answer            — LLM output
            confidence        — "HIGH" | "LOW" | "NO_CONTEXT"
            confidence_reason — human-readable explanation of the verdict
            eval_scores       — dict from evaluate_rag(), or None

        Returns:
            A flat-ish dict ready to be serialised to JSON.
        """
        # Build a set of kept chunk ids for quick lookup
        kept_ids = {c.get("id") for c in ranked_chunks}

        # Annotate every FAISS candidate with the reranker's decision
        reranker_decisions = []
        for c in faiss_candidates:
            chunk_id = c.get("id")
            kept = chunk_id in kept_ids
            rerank_score = next(
                (r.get("rerank_score") for r in ranked_chunks if r.get("id") == chunk_id),
                None,
            )
            reranker_decisions.append(
                {
                    "chunk_id":       chunk_id,
                    "source":         c.get("source"),
                    "retrieval_score": c.get("retrieval_score"),
                    "rerank_score":   rerank_score,
                    "kept":           kept,
                    "drop_reason": None if kept else (
                        "below_rerank_threshold"
                        if rerank_score is not None and rerank_score < rerank_threshold
                        else "not_scored_by_reranker"
                    ),
                    "content_preview": c.get("content", "")[:120],
                }
            )

        # Final selected chunks (clean summary)
        final_chunks = [
            {
                "chunk_id":        c.get("id"),
                "source":          c.get("source"),
                "retrieval_score": c.get("retrieval_score"),
                "rerank_score":    c.get("rerank_score"),
                "content_preview": c.get("content", "")[:120],
            }
            for c in ranked_chunks
        ]

        return {
            "query":              query,
            "confidence":         confidence,
            "confidence_reason":  confidence_reason,
            "answer":             answer,
            "context_length":     context_length,
            "faiss_candidates":   len(faiss_candidates),
            "chunks_after_rerank": len(ranked_chunks),
            "reranker_decisions": reranker_decisions,
            "final_chunks":       final_chunks,
            "evaluation":         eval_scores,
        }

    # ── Pretty terminal summary ───────────────────────────────────────────────

    @staticmethod
    def print_summary(trace: Dict[str, Any]) -> None:
        """Print a human-readable trace summary to stdout."""
        conf = trace["confidence"]
        conf_icon = {"HIGH": "🟢", "LOW": "🟡", "NO_CONTEXT": "🔴"}.get(conf, "⚪")

        print("\n" + "─" * 60)
        print(f"📋 TRACE SUMMARY")
        print("─" * 60)
        print(f"  Query      : {trace['query']}")
        print(f"  Confidence : {conf_icon} {conf}  ({trace['confidence_reason']})")
        print(f"  Candidates : {trace['faiss_candidates']} from FAISS  →  "
              f"{trace['chunks_after_rerank']} after rerank")
        print(f"  Context    : {trace['context_length']} chars")

        print("\n  Reranker decisions:")
        for d in trace["reranker_decisions"]:
            status = "✅ KEPT   " if d["kept"] else "❌ DROPPED"
            rs = f"{d['rerank_score']:.4f}" if d["rerank_score"] is not None else "  N/A  "
            print(f"    {status}  rerank={rs}  retrieval={d['retrieval_score']:.4f}"
                  f"  [{d['source']}]  \"{d['content_preview']}...\"")

        if trace["evaluation"]:
            print("\n  Evaluation:")
            for k, v in trace["evaluation"].items():
                print(f"    {k:<22} {v}")

        print("─" * 60)
        print(f"  ✅ Answer  : {trace['answer'][:200]}")
        print("─" * 60)