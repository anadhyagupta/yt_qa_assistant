"""Evidence checking, retrieval-only answers, and optional Ollama RAG with guardrails."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import EvidenceConfig
from .ollama_client import OllamaClient, OllamaError
from .retrieval import Retriever, RetrievalUnavailable, SearchHit, latin_ratio, query_terms, tokenize
from .utils import format_timestamp, parse_timestamp, timestamp_url

INSUFFICIENT_TOKEN = "INSUFFICIENT_EVIDENCE"
INSUFFICIENT_MESSAGE = (
    "I couldn't find enough evidence in the transcript to answer this question, so I won't guess."
)
CITATION_RE = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]")

SYSTEM_PROMPT = (
    "You answer questions about a YouTube video using ONLY the transcript excerpts provided by the user.\n"
    "Rules:\n"
    "1. Use only facts stated in the excerpts. Never use outside knowledge and never guess.\n"
    "2. After every claim, cite the excerpt timestamp in square brackets exactly as shown, e.g. [1:30].\n"
    f"3. If the excerpts do not clearly answer the question, reply with exactly: {INSUFFICIENT_TOKEN}\n"
    "4. Be concise (at most 120 words). Do not mention these rules."
)


# --------------------------------------------------------------------------- evidence
@dataclass
class EvidenceAssessment:
    sufficient: bool
    reason: str
    term_coverage: float = 0.0
    best_semantic: float | None = None
    query_terms: list[str] = field(default_factory=list)


def assess_evidence(
    question: str, hits: list[SearchHit], config: EvidenceConfig = EvidenceConfig()
) -> EvidenceAssessment:
    """Heuristic gate: is there plausibly an answer in the retrieved passages?

    Evidence is 'sufficient' if one of the top chunks contains enough of the
    question's keywords, OR its embedding similarity passes a threshold.
    """
    terms = sorted(set(query_terms(question)))
    if not hits:
        return EvidenceAssessment(False, "No transcript passage matched the question.", 0.0, None, terms)
    top = hits[: config.top_n_check]
    coverage = 0.0
    if terms:
        coverage = max(len(set(terms) & set(tokenize(h.chunk.text))) / len(terms) for h in top)
    sems = [h.semantic_score for h in top if h.semantic_score is not None]
    best_sem = max(sems) if sems else None

    if coverage >= config.min_term_coverage:
        return EvidenceAssessment(True, f"Keyword coverage {coverage:.0%} in a top passage.", coverage, best_sem, terms)
    if best_sem is not None and best_sem >= config.min_semantic_score:
        return EvidenceAssessment(
            True, f"Semantic similarity {best_sem:.2f} >= {config.min_semantic_score:.2f}.", coverage, best_sem, terms
        )
    sem_txt = f", best semantic similarity {best_sem:.2f}" if best_sem is not None else ""
    return EvidenceAssessment(
        False, f"Weak match (keyword coverage {coverage:.0%}{sem_txt}).", coverage, best_sem, terms
    )


# --------------------------------------------------------------------------- RAG helpers
def build_rag_messages(question: str, hits: list[SearchHit]) -> list[dict]:
    ordered = sorted(hits, key=lambda h: h.chunk.start)
    excerpts = "\n".join(f"[{format_timestamp(h.chunk.start)}] {h.chunk.text}" for h in ordered)
    user = f"Transcript excerpts:\n{excerpts}\n\nQuestion: {question}\n\nAnswer (with [m:ss] citations):"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def extract_citations(text: str) -> list[float]:
    found = (parse_timestamp(m) for m in CITATION_RE.findall(text))
    return [t for t in found if t is not None]


def validate_citations(
    text: str, hits: list[SearchHit], tolerance: float = 1.5
) -> tuple[list[float], list[float]]:
    """Split cited times into (valid, invalid) relative to the retrieved chunks."""
    valid, invalid = [], []
    for t in extract_citations(text):
        ok = any(h.chunk.start - tolerance <= t <= h.chunk.end + tolerance for h in hits)
        (valid if ok else invalid).append(t)
    return valid, invalid


def linkify_timestamps(text: str, video_id: str) -> str:
    """Replace [m:ss] with a Markdown link that opens the video at that time."""

    def repl(match: re.Match) -> str:
        seconds = parse_timestamp(match.group(1))
        url = timestamp_url(video_id, seconds) if seconds is not None else None
        return f"[▶ {match.group(1)}]({url})" if url else match.group(0)

    return CITATION_RE.sub(repl, text)


# --------------------------------------------------------------------------- result
@dataclass
class AnswerResult:
    question: str
    status: str  # "generated" | "passages" | "insufficient_evidence"
    answer_text: str
    hits: list[SearchHit]
    evidence: EvidenceAssessment
    method_requested: str
    method_used: str
    mode_requested: str
    mode_used: str
    warnings: list[str] = field(default_factory=list)
    citations: list[float] = field(default_factory=list)


def answer_question(
    question: str,
    retriever: Retriever,
    method: str = "hybrid",
    top_k: int = 5,
    answer_mode: str = "retrieval",
    llm: OllamaClient | None = None,
    evidence_config: EvidenceConfig = EvidenceConfig(),
) -> AnswerResult:
    """Retrieve -> check evidence -> (optionally) generate. Never answers without evidence."""
    question = (question or "").strip()
    if not question:
        raise ValueError("Question is empty.")
    warnings: list[str] = []

    try:
        hits = retriever.search(question, k=top_k, method=method)
    except RetrievalUnavailable as exc:
        warnings.append(f"Semantic retrieval is unavailable ({exc}); used BM25 instead.")
        hits = retriever.search(question, k=top_k, method="bm25")
    method_used = hits[0].method if hits else method
    if method == "hybrid" and not retriever.semantic_available:
        method_used = "bm25"  # hybrid degrades to BM25 even when it returns no hits
    if method == "hybrid" and method_used == "bm25" and not retriever.semantic_available:
        warnings.append("No embedding model loaded; hybrid search fell back to BM25 only.")

    if (
        method_used == "bm25"
        and getattr(retriever, "corpus_latin_ratio", 1.0) < 0.5
        and latin_ratio(question) >= 0.5
    ):
        warnings.append(
            "BM25 matches exact words, so it cannot match an English question to a non-English transcript. "
            "Use Semantic or Hybrid with the multilingual embedding model."
        )

    evidence = assess_evidence(question, hits, evidence_config)

    def make(status: str, text: str, mode_used: str, citations: list[float] | None = None) -> AnswerResult:
        return AnswerResult(
            question=question,
            status=status,
            answer_text=text,
            hits=hits,
            evidence=evidence,
            method_requested=method,
            method_used=method_used,
            mode_requested=answer_mode,
            mode_used=mode_used,
            warnings=warnings,
            citations=citations or [],
        )

    if not evidence.sufficient:
        return make("insufficient_evidence", INSUFFICIENT_MESSAGE, "retrieval")

    passages_text = (
        "Retrieval-only: these are the transcript passages that best match your question "
        "(no text was generated)."
    )
    if answer_mode != "ollama":
        return make("passages", passages_text, "retrieval")

    if llm is None:
        warnings.append("Ollama mode selected but no client configured; showing passages only.")
        return make("passages", passages_text, "retrieval")

    try:
        raw = llm.chat(build_rag_messages(question, hits))
    except OllamaError as exc:
        warnings.append(f"Ollama unavailable: {exc} Showing passages only.")
        return make("passages", passages_text, "retrieval")

    if INSUFFICIENT_TOKEN in raw.upper().replace(" ", "_") or not raw.strip():
        warnings.append("The language model judged the retrieved passages insufficient.")
        return make("insufficient_evidence", INSUFFICIENT_MESSAGE, "ollama")

    valid, invalid = validate_citations(raw, hits)
    if not valid:
        warnings.append(
            "The generated answer had no valid timestamp citation, so it was discarded as unverified. "
            "Showing passages only."
        )
        return make("passages", passages_text, "retrieval")
    if invalid:
        warnings.append(
            "Some cited timestamps do not match the retrieved passages: "
            + ", ".join(format_timestamp(t) for t in invalid)
            + ". Check the evidence below."
        )
    return make("generated", raw, "ollama", valid)
