"""Text embeddings for similarity. Backends:

  fastembed  local open-weights model (default, BAAI/bge-small-en-v1.5): anyone can reproduce it offline
  openai     OpenAI embeddings API (text-embedding-3-small)
  lexical    TF-IDF cosine, no dependencies; used in tests. Lexical, not semantic.

Long answers are split into chunks of `chunk_words` words, each chunk is embedded, and the unit-normalized
mean of the chunk vectors is the answer vector. Similarity is cosine similarity.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any

Vector = list[float] | dict[str, float]


def cosine(a: Vector, b: Vector) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) > len(b):
            a, b = b, a
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
    else:
        dot = sum(x * y for x, y in zip(a, b, strict=True))  # type: ignore[arg-type]
        na = math.sqrt(sum(x * x for x in a))  # type: ignore[union-attr]
        nb = math.sqrt(sum(y * y for y in b))  # type: ignore[union-attr]
    if na == 0 or nb == 0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def chunk_words(text: str, n: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    return [" ".join(words[i : i + n]) for i in range(0, len(words), n)]


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Embedder:
    backend = "base"

    def __init__(self, model: str | None = None, chunk: int = 250):
        self.model = model
        self.chunk = chunk

    def describe(self) -> dict[str, Any]:
        return {"backend": self.backend, "model": self.model, "chunk_words": self.chunk}

    def embed(self, texts: list[str]) -> list[Vector]:
        raise NotImplementedError


class LexicalEmbedder(Embedder):
    """TF-IDF over word unigrams, fitted on the texts passed in one call (pass all texts being compared together)."""

    backend = "lexical"
    _tok = re.compile(r"[a-z0-9']+")

    def embed(self, texts: list[str]) -> list[Vector]:
        docs = [Counter(self._tok.findall(t.lower())) for t in texts]
        df: Counter[str] = Counter()
        for d in docs:
            df.update(d.keys())
        n = len(docs)
        out: list[Vector] = []
        for d in docs:
            total = sum(d.values()) or 1
            out.append({w: (c / total) * (math.log((1 + n) / (1 + df[w])) + 1) for w, c in d.items()})
        return out


class FastEmbedEmbedder(Embedder):
    backend = "fastembed"

    def __init__(self, model: str | None = None, chunk: int = 250):
        super().__init__(model or "BAAI/bge-small-en-v1.5", chunk)
        try:
            from fastembed import TextEmbedding
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise RuntimeError("fastembed is not installed: pip install 'model-ledger[embeddings]'") from e
        cache = os.environ.get("FASTEMBED_CACHE_PATH")
        self._m = (
            TextEmbedding(model_name=self.model, cache_dir=cache)
            if cache
            else TextEmbedding(model_name=self.model)
        )

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        try:
            import fastembed

            d["library_version"] = getattr(fastembed, "__version__", None)
        except ImportError:  # pragma: no cover
            pass
        return d

    def embed(self, texts: list[str]) -> list[Vector]:
        chunks: list[str] = []
        owners: list[int] = []
        for i, t in enumerate(texts):
            for c in chunk_words(t, self.chunk):
                chunks.append(c)
                owners.append(i)
        vecs = [list(map(float, v)) for v in self._m.embed(chunks, batch_size=32)]
        dim = len(vecs[0]) if vecs else 0
        sums = [[0.0] * dim for _ in texts]
        counts = [0] * len(texts)
        for i, v in zip(owners, vecs, strict=True):
            counts[i] += 1
            s = sums[i]
            for j, x in enumerate(v):
                s[j] += x
        return [_normalize([x / max(1, counts[i]) for x in s]) for i, s in enumerate(sums)]


class OpenAIEmbedder(Embedder):
    backend = "openai"

    def __init__(self, model: str | None = None, chunk: int = 250):
        super().__init__(model or "text-embedding-3-small", chunk)

    def embed(self, texts: list[str]) -> list[Vector]:
        import httpx

        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is required for the openai embedding backend")
        out: list[Vector] = []
        with httpx.Client(timeout=120) as client:
            for i in range(0, len(texts), 64):
                batch = [t[:24000] or " " for t in texts[i : i + 64]]
                r = client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": self.model, "input": batch},
                )
                r.raise_for_status()
                out.extend(
                    _normalize(d["embedding"]) for d in sorted(r.json()["data"], key=lambda d: d["index"])
                )
        return out


def get_embedder(cfg: dict[str, Any]) -> Embedder:
    backend = cfg.get("backend", "fastembed")
    model = cfg.get("model")
    chunk = int(cfg.get("chunk_words", 250))
    if backend == "fastembed":
        return FastEmbedEmbedder(model, chunk)
    if backend == "openai":
        return OpenAIEmbedder(model, chunk)
    if backend == "lexical":
        return LexicalEmbedder(None, chunk)
    raise ValueError(f"unknown embedding backend '{backend}'")
