# RAG Knowledge Assistant

An end-to-end Retrieval-Augmented Generation system that answers questions using only grounded context — no hallucinations, no black-box outputs.

Built with a focus on explainability, observability, and real-world RAG evaluation.

- Multi-query retrieval + reranking pipeline
- Fully local (Ollama + FAISS)
- Traceable outputs with evaluation metrics
- Interactive Streamlit dashboard

---

## Screenshots

Designed to make LLM outputs debuggable, not just usable.

### 1. Main query interface — HIGH confidence answer

![High confidence answer](./docs/screenshots/main_query.png)

---

### 2. Evaluation metrics panel

![Evaluation metrics](./docs/screenshots/evaluation_metrics.png)

---

### 3. Query variants — rewriting in action

![Query variants](./docs/screenshots/query_variants.png)

---

### 4. Retrieval details — chunks kept and scored

![Retrieval details](./docs/screenshots/retrieval_details.png)

---

### 5. NO_CONTEXT response — refusal without hallucination

![No context response](./docs/screenshots/no_context_response.png)

---

## What makes this different

Most RAG demos stop at retrieval + generation.

This system goes further:

- Shows exactly which chunks influenced the answer
- Filters irrelevant context using cross-encoder reranking
- Refuses to answer when context is missing
- Logs full pipeline traces for debugging and analysis

This is closer to how production RAG systems are built.

---

## Evaluation results

| Metric | Score | Evaluated on |
|---|---|---|
| Faithfulness | 0.85 avg | 100 queries |
| Answer relevance | 0.88 avg | 100 queries |
| Context precision | 0.82 avg | 100 queries |
| Context Recall | 0.79 avg | 100 queries |


Scores computed using the built-in evaluation framework across a mixed query set (factual, ambiguous, and out-of-scope queries).

---

## What this project does

Answers questions strictly from your data — if the answer isn’t in the corpus, it refuses instead of hallucinating.

Instead of relying on a single LLM call, it uses a structured pipeline:

- rewrites the user query for better semantic coverage
- retrieves candidates using FAISS
- reranks results using a cross-encoder
- builds a compact context window
- generates a grounded answer using an LLM
- evaluates and logs every step

Every response is explainable and reproducible.

---

## Why this matters

Most LLM apps are black boxes.

This system is designed to show:

- what was retrieved
- why it was retrieved
- what was discarded
- how the final answer was formed

It is built for observability, debugging, and real-world RAG evaluation.

---

## Architecture

```
User Query
    │
    ▼
Query Rewriting
    │  Generates alternative query formulations
    │
    ▼
Vector Search (FAISS)
    │  Retrieves relevant chunks from embeddings
    │
    ▼
Cross-Encoder Reranking
    │  Improves precision by scoring query–chunk pairs
    │
    ▼
Context Builder
    │  Deduplicates and trims context window
    │
    ▼
LLM Generation (Ollama - Llama 3.2)
    │  Produces grounded response from context only
    │
    ▼
Evaluation Layer
    │  Computes faithfulness, relevance, precision
    │
    ▼
Trace Logger
       Stores full pipeline execution (JSONL)
```

---

## Features

- Multi-query expansion for better retrieval coverage
- FAISS-based semantic search
- Cross-encoder reranking for precision
- Strict context-grounded LLM prompting
- Automatic hallucination suppression
- Evaluation metrics for every response
- Full pipeline trace logging (debuggable outputs)
- Streamlit dashboard for interaction

---

## Tech Stack

| Component               | Library / Tool                                                   |
| ----------------------- | ---------------------------------------------------------------- |
| Vector search           | FAISS (`faiss-cpu`)                                              |
| Bi-encoder embeddings   | `sentence-transformers` — `all-MiniLM-L6-v2`                     |
| Cross-encoder reranking | `sentence-transformers` — `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM inference           | Ollama — `llama3.2`                                              |
| UI                      | Streamlit                                                        |
| Data handling           | NumPy, pandas                                                    |

---

## Project Structure

```
rag-project
├── app.py                 Streamlit dashboard
├── search.py              RAG pipeline orchestrator
├── query_rewriter.py      Query expansion module
├── rerank.py              Cross-encoder reranking
├── llm.py                 Local LLM interface (Ollama)
├── evaluation.py          Evaluation metrics
├── logger.py              JSONL trace logging
├── index.py               FAISS index builder
├── loader.py              Data ingestion and chunking
├── embeddings.py          Embedding utilities
├── debug.py               Retrieval inspection tool
├── data/
│   ├── raw/               Source documents
│   ├── faiss.index        Vector index
│   ├── meta.json          Chunk metadata
│   └── logs/
│       └── traces.jsonl   Execution traces
└── docs/
    └── screenshots        UI screenshots
```

---

## How it works

1. User asks a question
2. System rewrites query into multiple variants
3. FAISS retrieves relevant document chunks
4. Cross-encoder reranks results
5. Top chunks are assembled into context
6. LLM generates answer strictly from context
7. System evaluates answer quality
8. Full trace is logged for debugging

---

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running locally
- Llama 3.2 pulled via Ollama

```bash
ollama pull llama3.2
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Prepare the corpus

Place any `.txt` files in `data/raw/` and update the `FILES` list in `loader.py` to match. The system works with any text corpus — documentation, research papers, internal knowledge bases.

To add or change source files, update the `FILES` list in `loader.py`.

### Build the FAISS index

This step encodes all document chunks and writes the index and metadata to disk. Run once, or re-run whenever the corpus changes.

```bash
python index.py
```

---

## Running the Project

### Streamlit dashboard

```bash
streamlit run app.py
```

The dashboard loads all models once on startup (cached via `@st.cache_resource`). Subsequent queries within the session reuse the loaded models without reloading.

### Command-line interface

```bash
python search.py
```

Prompts for a question, runs the full pipeline, and prints the answer, evaluation scores, and query variants to stdout. Appends a trace to `data/logs/traces.jsonl`.

### Debug retrieval

To inspect raw FAISS retrieval results for any query without running the full pipeline:

```bash
python debug.py
```

---

## Evaluation Metrics

All scores are in [0.0, 1.0].

**Faithfulness** — for each sentence in the answer, computes the fraction of its content tokens (stopwords removed) that appear in the retrieved context. Averaged across sentences. A sentinel response ("Not found in provided data.") scores 1.0 — the model correctly refused rather than hallucinating.

**Answer relevance** — Jaccard similarity between content tokens in the question and the answer, with a minimum floor applied if any overlap exists. Accounts for cases where the answer uses different vocabulary than the question.

**Context precision** — 70% weight on the normalised top rerank score + 30% weight on the fraction of retrieved chunks with a positive cross-encoder score. Designed so a single highly relevant chunk still scores well, rather than being dragged down by averaging across all chunks.

**Latency** — wall-clock time for the evaluation pass (not the full pipeline end-to-end).

---

## Design principles

This system was built with three core goals:

1. Transparency over abstraction
   Every step in the pipeline is visible and inspectable.

2. Retrieval first, generation second
   The LLM is constrained by retrieved context, not free generation.

3. Reproducibility over randomness
   Evaluation and scoring are deterministic, not model-dependent.

---

## Notes

- Works fully offline (after model download)
- Designed for small-to-medium corpora
- FAISS Flat index used for simplicity and accuracy
- Query rewriting gracefully falls back if LLM fails
- Every query is traceable end-to-end
