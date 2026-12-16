"""Hybrid retrieval: BM25 + sentence embeddings (FAISS) + Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .chunking import Chunk
from .config import DEFAULT_EMBEDDING_MODEL, DEFAULT_MULTILINGUAL_MODEL, RRF_K

METHODS = ("bm25", "semantic", "hybrid")

STOPWORDS = frozenset(
    """a about above after again all also am an and any are aren't as at be because been before being below between
    both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from
    further had hadn't has hasn't have haven't having he her here hers him his how i if in into is isn't it its it's
    just me more most my no nor not now of off on once only or other our out over own same she should so some such
    than that the their them then there these they this those through to too under until up us very was wasn't we
    were weren't what when where which while who whom why will with won't would you your yours t s d ll m re ve
    get got let lets also really like one
    video speaker say says said mention mentions mentioned talk talks talked discuss discusses discussed explain
    explains explained tell tells""".split()
) | frozenset(
    # small set of very common Hindi function words
    """का की के को में से पर और है हैं था थी थे हो हूं यह वह ये वे एक भी तो कि जो कर करें करना क्या क्यों कैसे कब
    कहां कौन नहीं या लिए इस उस इन उन तक""".split()
)


class RetrievalUnavailable(RuntimeError):
    """Raised when a requested retrieval method cannot run (e.g. no embedding model)."""


# --------------------------------------------------------------------------- tokenising
def _stem(token: str) -> str:
    """Very light suffix stripping (ASCII only) so 'plants'/'plant', 'watering'/'water' match."""
    if not token.isascii() or not token.isalpha():
        return token
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


# \w alone splits Indic words at vowel signs (matras are combining marks), so the Indic
# blocks U+0900-U+0DFF are added explicitly (the danda marks U+0964/U+0965 are excluded).
_TOKEN_RE = re.compile(r"[\w\u0900-\u0963\u0966-\u0DFF]+")


def latin_ratio(text: str) -> float:
    """Share of alphabetic characters that are ASCII letters (1.0 if there are no letters)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 1.0
    return sum(c.isascii() for c in letters) / len(letters)


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [_stem(t) for t in tokens]


def query_terms(text: str) -> list[str]:
    """Keywords of a question. Falls back to all tokens if everything was a stopword."""
    terms = tokenize(text, remove_stopwords=True)
    return terms or tokenize(text, remove_stopwords=False)


# --------------------------------------------------------------------------- embedders
class Embedder:
    """Interface: encode(texts) -> float32 array (n, d), rows L2-normalised."""

    name = "embedder"

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer  # lazy: heavy import

        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.asarray(vectors, dtype="float32")


class HashingEmbedder(Embedder):
    """Deterministic hashed bag-of-words vectors.

    FOR TESTS / OFFLINE SMOKE RUNS ONLY. It is NOT a semantic model: it only
    captures word overlap, so never use its numbers to judge semantic retrieval.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hashing-bow-{dim} (test-only, not semantic)"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                out[row, zlib.crc32(tok.encode("utf-8")) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


_EMBEDDER_CACHE: dict[str, Embedder] = {}


def resolve_embedding_model(choice: str = "auto", transcript_language: str | None = None) -> str:
    """Map a UI/CLI choice to a Sentence Transformers model name.

    'english' | 'multilingual' | 'auto' (English model for English/unknown transcripts,
    multilingual otherwise) | any other string is treated as a custom model name.
    """
    value = (choice or "auto").strip()
    if value.lower() == "english":
        return DEFAULT_EMBEDDING_MODEL
    if value.lower() == "multilingual":
        return DEFAULT_MULTILINGUAL_MODEL
    if value.lower() == "auto":
        base = (transcript_language or "en").split("-")[0].lower()
        return DEFAULT_EMBEDDING_MODEL if base == "en" else DEFAULT_MULTILINGUAL_MODEL
    return value


def get_default_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Embedder:
    """Load (once per process) the default Sentence Transformers model."""
    if model_name not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[model_name] = SentenceTransformerEmbedder(model_name)
    return _EMBEDDER_CACHE[model_name]


# --------------------------------------------------------------------------- indexes
class BM25Index:
    def __init__(self, chunks: Sequence[Chunk]):
        from rank_bm25 import BM25Okapi

        self._doc_tokens = [tokenize(c.text) for c in chunks]
        self._token_sets = [set(t) for t in self._doc_tokens]
        self._bm25 = BM25Okapi(self._doc_tokens) if any(self._doc_tokens) else None

    def ranked(self, query: str) -> list[tuple[int, float]]:
        """(chunk index, score) sorted best-first, only chunks sharing >=1 query term."""
        if self._bm25 is None:
            return []
        q_tokens = query_terms(query)
        scores = self._bm25.get_scores(q_tokens)
        q_set = set(q_tokens)
        pairs = [(i, float(scores[i])) for i in range(len(scores)) if q_set & self._token_sets[i]]
        pairs.sort(key=lambda p: (-p[1], p[0]))
        return pairs


class SemanticIndex:
    """Cosine-similarity index (FAISS IndexFlatIP, numpy fallback)."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder):
        self.embedder = embedder
        vectors = np.ascontiguousarray(embedder.encode([c.text for c in chunks]), dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embedder returned an unexpected shape.")
        self._vectors = vectors
        self._faiss = None
        self.backend = "numpy"
        try:
            import faiss

            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self._faiss = index
            self.backend = "faiss"
        except ImportError:
            pass

    def ranked(self, query: str) -> list[tuple[int, float]]:
        """All chunks as (index, cosine similarity), best-first."""
        qv = np.ascontiguousarray(self.embedder.encode([query]), dtype="float32")
        n = self._vectors.shape[0]
        if self._faiss is not None:
            scores, ids = self._faiss.search(qv, n)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        sims = self._vectors @ qv[0]
        order = np.argsort(-sims, kind="stable")
        return [(int(i), float(sims[i])) for i in order]


# --------------------------------------------------------------------------- fusion
def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """RRF: score(d) = sum over rankings of 1 / (k + rank_d), rank starting at 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


# --------------------------------------------------------------------------- retriever
@dataclass
class SearchHit:
    chunk: Chunk
    score: float  # score of the method that produced the ranking
    rank: int  # 1-based position in the returned list
    method: str  # method actually used: bm25 | semantic | hybrid
    bm25_score: float | None = None
    semantic_score: float | None = None  # cosine similarity if embeddings available
    bm25_rank: int | None = None
    semantic_rank: int | None = None


class Retriever:
    """One object, three comparable retrieval methods over the same chunks."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder | None = None,
        rrf_k: int = RRF_K,
        candidate_pool: int = 30,
    ):
        if not chunks:
            raise ValueError("Cannot build a retriever from zero chunks.")
        self.chunks = list(chunks)
        self.rrf_k = rrf_k
        self.candidate_pool = candidate_pool
        self._bm25 = BM25Index(self.chunks)
        self._semantic: SemanticIndex | None = None
        self.semantic_error: str | None = None
        self.embedder_name: str | None = embedder.name if embedder else None
        self.corpus_latin_ratio = latin_ratio(" ".join(c.text for c in self.chunks))
        if embedder is not None:
            try:
                self._semantic = SemanticIndex(self.chunks, embedder)
            except Exception as exc:
                self.semantic_error = f"{type(exc).__name__}: {exc}"

    @property
    def semantic_available(self) -> bool:
        return self._semantic is not None

    @property
    def semantic_backend(self) -> str | None:
        return self._semantic.backend if self._semantic else None

    def search(self, query: str, k: int = 5, method: str = "hybrid") -> list[SearchHit]:
        if method not in METHODS:
            raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}.")
        query = (query or "").strip()
        if not query:
            return []
        k = max(1, min(int(k), len(self.chunks)))

        bm25_ranked = self._bm25.ranked(query)
        sem_ranked = self._semantic.ranked(query) if self._semantic else []
        if method == "semantic" and self._semantic is None:
            raise RetrievalUnavailable(self.semantic_error or "no embedding model loaded")
        if method == "hybrid" and self._semantic is None:
            method = "bm25"  # graceful degradation; hit.method reports it

        bm25_score = dict(bm25_ranked)
        sem_score = dict(sem_ranked)
        bm25_rank = {idx: r for r, (idx, _) in enumerate(bm25_ranked, start=1)}
        sem_rank = {idx: r for r, (idx, _) in enumerate(sem_ranked, start=1)}

        if method == "bm25":
            ordered = bm25_ranked[:k]
        elif method == "semantic":
            ordered = sem_ranked[:k]
        else:
            pool = max(self.candidate_pool, k)
            fused = reciprocal_rank_fusion(
                [[i for i, _ in bm25_ranked[:pool]], [i for i, _ in sem_ranked[:pool]]], k=self.rrf_k
            )
            ordered = fused[:k]

        return [
            SearchHit(
                chunk=self.chunks[idx],
                score=score,
                rank=position,
                method=method,
                bm25_score=bm25_score.get(idx),
                semantic_score=sem_score.get(idx),
                bm25_rank=bm25_rank.get(idx),
                semantic_rank=sem_rank.get(idx),
            )
            for position, (idx, score) in enumerate(ordered, start=1)
        ]
