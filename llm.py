"""
llm.py — LLM answer generation via Ollama

Responsibilities:
  - Build a strict, grounded prompt that forces the model to answer ONLY from
    the provided context and to refuse gracefully when the answer is absent.
  - Call the Ollama HTTP endpoint with deterministic settings.
  - Return the raw answer string (no post-processing — callers decide).

Anti-hallucination strategy:
  1. System role is explicit: "retrieval-only QA system."
  2. Rules are numbered and unambiguous — no hedge language like "try to."
  3. The exact refusal string is specified so callers can detect it.
  4. temperature=0 enforces greedy decoding → no creative deviation.
  5. Context is delimited with XML-style tags so the model cannot confuse
     context text with instructions (prompt-injection hardening).
"""

import requests
from typing import List, Dict

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"

# Callers can check `answer == NO_ANSWER_SENTINEL` to detect retrieval failure.
NO_ANSWER_SENTINEL = "Not found in provided data."

# ── Prompt template ───────────────────────────────────────────────────────────
_SYSTEM_BLOCK = """\
You are a retrieval-only question-answering system.

STRICT RULES — follow every rule without exception:
1. Answer ONLY using information explicitly present in the <context> block below.
2. Do NOT use any knowledge from your training data.
3. Do NOT infer, extrapolate, or guess.
4. Do NOT add explanations, opinions, or caveats that are not in the context.
5. If the answer is not explicitly stated in the context, respond with exactly:
   Not found in provided data.
6. Keep the answer concise and directly extracted from the context.
7. Never fabricate sources, names, numbers, or facts.\
"""

_PROMPT_TEMPLATE = """\
{system}

<context>
{context}
</context>

<question>
{question}
</question>

Answer (from context only):"""


def _build_prompt(question: str, context: str) -> str:
    return _PROMPT_TEMPLATE.format(
        system=_SYSTEM_BLOCK,
        context=context.strip(),
        question=question.strip(),
    )


# ── LLM call ─────────────────────────────────────────────────────────────────

def generate_answer(question: str, context: str) -> str:
    """
    Generate a grounded answer for *question* using *context*.

    Returns the model's answer string, or NO_ANSWER_SENTINEL if context is
    empty / the model signals the answer is absent.

    Raises:
        requests.RequestException — on network / Ollama failures (let callers
        handle so they can log and surface a user-friendly message).
    """
    if not context or not context.strip():
        return NO_ANSWER_SENTINEL

    prompt = _build_prompt(question, context)

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,       # greedy decoding — deterministic
                "top_p": 1.0,
                "repeat_penalty": 1.1,  # slight penalty to curb verbosity
                "num_predict": 512,     # cap output tokens; answers should be short
            },
        },
        timeout=90,
    )
    response.raise_for_status()

    answer = response.json().get("response", "").strip()

    # Normalise empty responses to the sentinel
    if not answer:
        return NO_ANSWER_SENTINEL

    return answer