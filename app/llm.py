"""Thin wrappers over Ollama. FAKE_MODELS=1 gives a deterministic offline stand-in for tests."""

import hashlib
import re
import httpx
import numpy as np
from . import config as C

DIM = 256


class LLMUnavailableError(RuntimeError):
    """Raised when Ollama is unreachable, times out, or returns an error."""


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype="float32")
    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) < 3:
            continue
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    return v


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised float32 matrix (n, d). Normalised => dot product == cosine."""
    if not texts:
        return np.zeros((0, DIM if C.FAKE_MODELS else 768), dtype="float32")
    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        # nomic-embed-text expects task prefixes; callers add 'search_document: ' / 'search_query: '
        try:
            r = httpx.post(
                f"{C.OLLAMA_URL}/api/embed",
                json={"model": C.EMBED_MODEL, "input": texts},
                timeout=120,
            )
            r.raise_for_status()
            m = np.array(r.json()["embeddings"], dtype="float32")
        except (httpx.RequestError, httpx.HTTPStatusError, KeyError, ValueError) as e:
            raise LLMUnavailableError(
                f"Embedding service error ({C.OLLAMA_URL}): {e}"
            ) from e
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def chat(system: str, user: str) -> str:
    """Call local Ollama chat model (or fake stand-in) and return the reply text."""
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]
    try:
        r = httpx.post(
            f"{C.OLLAMA_URL}/api/chat",
            timeout=180,
            json={
                "model": C.CHAT_MODEL,
                "stream": False,
                "options": {"temperature": 0.2, "num_ctx": 4096},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except (httpx.RequestError, httpx.HTTPStatusError, KeyError, ValueError) as e:
        raise LLMUnavailableError(
            f"Chat service error ({C.OLLAMA_URL}): {e}"
        ) from e
