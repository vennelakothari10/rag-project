"""
query_rewriter.py — LLM-powered query expansion before retrieval

Problem it solves:
  The embedding model matches vocabulary, not intent.  A user asking
  "how do I ace ML interviews?" will score poorly against a chunk titled
  "How to prepare for AI engineering interviews" — the words don't overlap
  enough for a strong cosine similarity hit.

  Query rewriting fixes this by using the LLM to generate 3 alternative
  phrasings of the original question before retrieval.  All 4 queries
  (original + 3 rewrites) are searched against FAISS, and the union of
  results is passed to the reranker.  The reranker then picks the best
  chunks regardless of which query surface form retrieved them.

Pipeline position:
  original query
      ↓  query_rewriter.py   (NEW — runs before FAISS)
  [original, rewrite_1, rewrite_2, rewrite_3]
      ↓  retrieve() × 4
  union of candidates (deduplicated by chunk id)
      ↓  rerank()
  top chunks → context → LLM

Design decisions:
  - Rewrites are generated with temperature=0.4 (slightly creative, not random)
  - If rewriting fails (Ollama down, timeout), the original query is used alone
    — the pipeline degrades gracefully, never crashes
  - Each rewrite targets a different angle: synonyms, technical phrasing,
    keyword extraction — giving FAISS maximum vocabulary surface area
  - We deduplicate retrieved chunks by chunk id before reranking so the
    cross-encoder never sees the same chunk twice
"""

import re
import requests
from typing import List

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL      = "llama3.2"

# ── Prompt ────────────────────────────────────────────────────────────────────

_REWRITE_PROMPT = """\
You are a query expansion assistant for a retrieval system.

Given a user question, generate exactly 3 alternative phrasings that would
help retrieve relevant documents. Each rewrite should:
  - Use different vocabulary and synonyms
  - Keep the same core intent
  - Be concise (under 15 words each)

Output ONLY the 3 rewrites, one per line, no numbering, no explanations,
no bullet points. Nothing else.

Original question: {query}

3 alternative phrasings:"""


# ── Core function ─────────────────────────────────────────────────────────────

def rewrite_query(query: str) -> List[str]:
    """
    Generate up to 3 alternative phrasings of *query* using the LLM.

    Returns a list starting with the original query, followed by rewrites:
      ["original query", "rewrite 1", "rewrite 2", "rewrite 3"]

    On any failure (network error, timeout, empty response), returns just
    the original query in a list — pipeline continues normally.

    Args:
        query: the original user question

    Returns:
        List of query strings (always at least 1 — the original)
    """
    if not query or not query.strip():
        return [query]

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model":  MODEL,
                "prompt": _REWRITE_PROMPT.format(query=query.strip()),
                "stream": False,
                "options": {
                    "temperature": 0.4,   # slight creativity for vocabulary variety
                    "num_predict": 120,   # 3 short lines — no need for more tokens
                },
            },
            timeout=30,
        )
        response.raise_for_status()

        raw = response.json().get("response", "").strip()

        if not raw:
            print("[rewriter] Empty response — using original query only")
            return [query]

        rewrites = _parse_rewrites(raw)

        if not rewrites:
            print("[rewriter] Could not parse rewrites — using original query only")
            return [query]

        all_queries = [query] + rewrites
        print(f"[rewriter] Generated {len(rewrites)} rewrite(s):")
        for i, q in enumerate(all_queries):
            label = "original" if i == 0 else f"rewrite {i}"
            print(f"           [{label}] {q}")

        return all_queries

    except requests.Timeout:
        print("[rewriter] Timeout — using original query only")
        return [query]

    except Exception as exc:
        print(f"[rewriter] Failed ({exc}) — using original query only")
        return [query]


def _parse_rewrites(raw: str) -> List[str]:
    """
    Parse the LLM output into a clean list of rewrite strings.

    Handles:
      - Numbered lists: "1. rewrite"  → "rewrite"
      - Bulleted lists: "- rewrite"   → "rewrite"
      - Plain lines:    "rewrite"     → "rewrite"
      - Filters empty lines and lines that look like meta-commentary
    """
    lines = raw.splitlines()
    rewrites = []

    for line in lines:
        # Strip leading numbering, bullets, dashes
        cleaned = re.sub(r"^[\s\d\.\-\*\)]+", "", line).strip()

        # Skip empty lines
        if not cleaned:
            continue

        # Skip lines that look like the LLM explaining itself
        if any(skip in cleaned.lower() for skip in [
            "here are", "alternative", "phrasing", "rewrite", "following"
        ]):
            continue

        # Skip lines that are too long (LLM went off-script)
        if len(cleaned.split()) > 20:
            continue

        rewrites.append(cleaned)

        if len(rewrites) == 3:   # we only want 3
            break

    return rewrites


# ── Deduplication helper (used by search.py) ──────────────────────────────────

def deduplicate_chunks(chunks_list: List[List[dict]]) -> List[dict]:
    """
    Merge multiple lists of chunks and deduplicate by chunk id.

    Preserves the order of first appearance — so chunks retrieved by the
    original query (highest semantic relevance) appear first, which gives
    the reranker the best ordering to start from.

    Args:
        chunks_list: list of chunk lists, e.g. [original_results, rewrite_1_results, ...]

    Returns:
        Flat deduplicated list of chunk dicts
    """
    seen_ids = set()
    merged = []

    for chunk_list in chunks_list:
        for chunk in chunk_list:
            chunk_id = chunk.get("id")
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                merged.append(chunk)

    return merged