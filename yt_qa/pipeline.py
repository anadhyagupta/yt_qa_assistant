"""High-level facade used by the Streamlit app (and any future extension backend)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from .answering import AnswerResult, answer_question
from .chunking import Chunk, build_chunks
from .config import ChunkConfig, DEFAULT_LANGUAGES, EvidenceConfig
from .ollama_client import OllamaClient
from .retrieval import Embedder, Retriever, get_default_embedder, resolve_embedding_model
from .transcript import Transcript, fetch_transcript, load_transcript_file
from .utils import extract_video_id
from .transcript import TranscriptError


class QAPipeline:
    """Holds one loaded video: transcript -> chunks -> retriever -> answers."""

    def __init__(
        self,
        embedder_factory: Callable[[], Embedder] | None = get_default_embedder,
        chunk_config: ChunkConfig = ChunkConfig(),
        evidence_config: EvidenceConfig = EvidenceConfig(),
        embedding_model: str = "auto",
    ):
        """embedding_model: 'auto' | 'english' | 'multilingual' | custom model name.

        It only applies when the default embedder factory is used. A custom zero-argument
        embedder_factory (e.g. HashingEmbedder in tests) is called as-is.
        """
        self.embedder_factory = embedder_factory
        self.embedding_model = embedding_model
        self._uses_model_registry = embedder_factory is get_default_embedder
        self.embedding_model_used: str | None = None
        self.chunk_config = chunk_config
        self.evidence_config = evidence_config
        self.transcript: Transcript | None = None
        self.chunks: list[Chunk] = []
        self.retriever: Retriever | None = None
        self.warnings: list[str] = []

    @property
    def is_ready(self) -> bool:
        return self.retriever is not None

    def load_transcript(self, transcript: Transcript) -> None:
        self.transcript = transcript
        self.warnings = list(transcript.warnings)
        self.chunks = build_chunks(transcript, config=self.chunk_config)
        if not self.chunks:
            self.retriever = None
            raise TranscriptError("The transcript contained no text to index.", "not_found")

        embedder = None
        self.embedding_model_used = None
        if self.embedder_factory is not None:
            try:
                if self._uses_model_registry:
                    self.embedding_model_used = resolve_embedding_model(self.embedding_model, transcript.language)
                    embedder = get_default_embedder(self.embedding_model_used)
                else:
                    embedder = self.embedder_factory()
            except Exception as exc:  # missing package, offline model download, etc.
                self.warnings.append(
                    f"Semantic model unavailable ({type(exc).__name__}: {exc}). Using BM25 only."
                    + self._bm25_language_note()
                )
        self.retriever = Retriever(self.chunks, embedder=embedder)
        if self.retriever.semantic_error:
            self.warnings.append(
                f"Semantic index failed ({self.retriever.semantic_error}). Using BM25 only."
                + self._bm25_language_note()
            )

    def _bm25_language_note(self) -> str:
        from .retrieval import latin_ratio

        if latin_ratio(" ".join(c.text for c in self.chunks)) < 0.5:
            return " Note: BM25 matches words, so English questions cannot match a non-English transcript without it."
        return ""

    def load_file(self, path: str | Path) -> Transcript:
        transcript = load_transcript_file(path)
        self.load_transcript(transcript)
        return transcript

    def load_url(
        self,
        url_or_id: str,
        languages: Iterable[str] = DEFAULT_LANGUAGES,
        allow_whisper_fallback: bool = False,
        whisper_model: str = "base",
        max_minutes: float = 30.0,
        progress: Callable[[str], None] | None = None,
    ) -> Transcript:
        video_id = extract_video_id(url_or_id)
        if video_id is None:
            raise TranscriptError(
                "That doesn't look like a valid YouTube URL or video ID.", "invalid_url"
            )
        transcript = fetch_transcript(
            video_id,
            languages=languages,
            allow_whisper_fallback=allow_whisper_fallback,
            whisper_model=whisper_model,
            max_minutes=max_minutes,
            progress=progress,
        )
        self.load_transcript(transcript)
        return transcript

    def ask(
        self,
        question: str,
        method: str = "hybrid",
        top_k: int = 5,
        answer_mode: str = "retrieval",
        llm: OllamaClient | None = None,
    ) -> AnswerResult:
        if self.retriever is None:
            raise RuntimeError("Load a transcript before asking questions.")
        return answer_question(
            question,
            self.retriever,
            method=method,
            top_k=top_k,
            answer_mode=answer_mode,
            llm=llm,
            evidence_config=self.evidence_config,
        )
