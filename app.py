"""Streamlit UI for the YouTube Q&A Assistant.  Run:  streamlit run app.py"""
from __future__ import annotations

import dataclasses

import streamlit as st

from yt_qa.answering import AnswerResult, linkify_timestamps
from yt_qa.config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL, SAMPLE_TRANSCRIPTS_DIR
from yt_qa.ollama_client import OllamaClient, OllamaError
from yt_qa.pipeline import QAPipeline
from yt_qa.transcript import TranscriptError
from yt_qa.config import EvidenceConfig
from yt_qa.utils import (
    format_timestamp,
    is_english,
    is_valid_video_id,
    language_label,
    timestamp_url,
    watch_url,
)

st.set_page_config(page_title="YouTube Q&A Assistant", page_icon="▶️", layout="wide")

METHOD_LABELS = {
    "hybrid": "Hybrid (BM25 + semantic, RRF)",
    "bm25": "BM25 (keyword)",
    "semantic": "Semantic (embeddings + FAISS)",
}

# ------------------------------------------------------------------ session state
for key, default in {"pipeline": None, "last_result": None, "player_start": 0, "load_error": None}.items():
    st.session_state.setdefault(key, default)


def set_player_start(seconds: int) -> None:
    st.session_state.player_start = int(seconds)


EMBEDDING_LABELS = {
    "auto": "Auto (English model for English videos, multilingual otherwise)",
    "english": "English only (all-MiniLM-L6-v2, ~90 MB)",
    "multilingual": "Multilingual (paraphrase-multilingual-MiniLM-L12-v2, ~0.5 GB)",
}


@st.cache_data(ttl=15, show_spinner=False)
def ollama_models(base_url: str) -> tuple[list[str], str | None]:
    try:
        return OllamaClient(base_url).list_models(), None
    except OllamaError as exc:
        return [], str(exc)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    method = st.selectbox("Retrieval method", list(METHOD_LABELS), format_func=METHOD_LABELS.get)
    top_k = st.slider("Passages to retrieve", 1, 10, 5)
    use_semantic = st.checkbox(
        "Enable semantic search",
        value=True,
        help="Loads a small Sentence Transformers model (one-time ~90 MB download). "
        "If unavailable, the app falls back to BM25.",
    )

    embedding_choice = st.selectbox(
        "Embedding model",
        list(EMBEDDING_LABELS),
        format_func=EMBEDDING_LABELS.get,
        help="Use a multilingual model to ask English questions about Hindi (or other non-English) "
        "transcripts. First use downloads the model once.",
    )
    with st.expander("Advanced: evidence strictness"):
        sem_threshold = st.slider(
            "Minimum semantic similarity",
            0.0,
            0.9,
            float(EvidenceConfig().min_semantic_score),
            0.01,
            help="Used when keywords can't match (e.g. English question, Hindi transcript). Higher = "
            "refuses more often. This default is an untuned heuristic; adjust it on your own videos.",
        )

    st.subheader("Answer mode")
    answer_mode_label = st.radio(
        "Mode", ["Retrieval-only (no LLM)", "Ollama RAG (optional)"], label_visibility="collapsed"
    )
    answer_mode = "ollama" if answer_mode_label.startswith("Ollama") else "retrieval"
    ollama_url = DEFAULT_OLLAMA_URL
    ollama_model = DEFAULT_OLLAMA_MODEL
    if answer_mode == "ollama":
        ollama_url = st.text_input("Ollama URL", DEFAULT_OLLAMA_URL)
        models, ollama_err = ollama_models(ollama_url)
        if ollama_err:
            st.warning(ollama_err + " Answers will fall back to retrieval-only.")
            ollama_model = st.text_input("Model name", DEFAULT_OLLAMA_MODEL)
        else:
            if models:
                ollama_model = st.selectbox("Model", models)
            else:
                st.warning(f"Ollama is running but has no models. Run: ollama pull {DEFAULT_OLLAMA_MODEL}")
                ollama_model = st.text_input("Model name", DEFAULT_OLLAMA_MODEL)

    st.subheader("If no captions exist")
    want_whisper = st.checkbox("Transcribe audio locally (faster-whisper)", value=False)
    whisper_ok = False
    whisper_model = "base"
    max_minutes = 30.0
    if want_whisper:
        whisper_ok = st.checkbox(
            "I have the right to download and transcribe this video's audio "
            "(my own content, or permitted by its license and YouTube's terms).",
            value=False,
        )
        whisper_model = st.selectbox("Whisper model", ["tiny", "base", "small"], index=1)
        max_minutes = st.number_input("Max video length (minutes)", 1.0, 240.0, 30.0, 5.0)
        st.caption("Runs on CPU; FFmpeg is used if found on PATH. Slow for long videos.")
    languages_text = st.text_input(
        "Preferred caption languages",
        "en",
        help="Comma-separated, in priority order. 'en' also accepts en-US, en-GB, en-IN. "
        "If none exist, another available language is used and clearly shown.",
    )

# ------------------------------------------------------------------ header + loading
st.title("▶️ YouTube Q&A Assistant")
st.caption("Ask questions about a video. Answers come only from the transcript and link to the exact moment.")

left, right = st.columns([3, 2], gap="large")


def make_pipeline() -> QAPipeline:
    from yt_qa.retrieval import get_default_embedder

    return QAPipeline(
        embedder_factory=get_default_embedder if use_semantic else None,
        embedding_model=embedding_choice,
    )


with left:
    source = st.radio("Source", ["YouTube URL", "Bundled sample transcript (offline)"], horizontal=True)
    if source == "YouTube URL":
        url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
        if st.button("Load transcript", type="primary"):
            st.session_state.load_error = None
            st.session_state.last_result = None
            st.session_state.player_start = 0
            status = st.empty()
            pipe = make_pipeline()
            try:
                with st.spinner("Fetching transcript and building the index..."):
                    pipe.load_url(
                        url,
                        languages=[x.strip() for x in languages_text.split(",") if x.strip()] or ["en"],
                        allow_whisper_fallback=want_whisper and whisper_ok,
                        whisper_model=whisper_model,
                        max_minutes=float(max_minutes),
                        progress=lambda msg: status.info(msg),
                    )
                st.session_state.pipeline = pipe
            except TranscriptError as exc:
                st.session_state.pipeline = None
                st.session_state.load_error = exc.message
                if exc.kind in {"disabled", "not_found"} and not (want_whisper and whisper_ok):
                    st.session_state.load_error += (
                        " You can enable local transcription in the sidebar (only for videos you may download)."
                    )
            status.empty()
    else:
        samples = sorted(SAMPLE_TRANSCRIPTS_DIR.glob("*.json"))
        choice = st.selectbox("Sample", samples, format_func=lambda p: p.stem) if samples else None
        if st.button("Load sample", type="primary") and choice:
            st.session_state.load_error = None
            st.session_state.last_result = None
            st.session_state.player_start = 0
            pipe = make_pipeline()
            try:
                with st.spinner("Building the index..."):
                    pipe.load_file(choice)
                st.session_state.pipeline = pipe
            except TranscriptError as exc:
                st.session_state.pipeline = None
                st.session_state.load_error = exc.message

    if st.session_state.load_error:
        st.error(st.session_state.load_error)

pipeline: QAPipeline | None = st.session_state.pipeline

# ------------------------------------------------------------------ player (right column)
with right:
    if pipeline and pipeline.transcript:
        vid = pipeline.transcript.video_id
        if is_valid_video_id(vid):
            st.video(watch_url(vid), start_time=int(st.session_state.player_start))
            st.caption(f"Player start: {format_timestamp(st.session_state.player_start)}")
        else:
            st.info("Sample transcript: there is no real video, so timestamps are shown without links.")


# ------------------------------------------------------------------ results rendering
def render_hits(result: AnswerResult, video_id: str, label: str) -> None:
    st.markdown(f"**{label}**")
    for hit in result.hits:
        c = hit.chunk
        span = f"{format_timestamp(c.start)}–{format_timestamp(c.end)}"
        url = timestamp_url(video_id, c.start)
        head = f"[▶ {span}]({url})" if url else f"⏱ {span}"
        bits = [f"rank {hit.rank}", result.method_used]
        if hit.bm25_rank:
            bits.append(f"BM25 #{hit.bm25_rank}")
        if hit.semantic_score is not None:
            bits.append(f"cos {hit.semantic_score:.2f}")
        st.markdown(f"{head}  ·  <small>{' · '.join(bits)}</small>", unsafe_allow_html=True)
        st.markdown(f"> {c.text}")
        st.button(
            "Play here",
            key=f"play_{result.question}_{c.chunk_id}",
            on_click=set_player_start,
            args=(int(c.start),),
            disabled=not is_valid_video_id(video_id),
        )


with left:
    if pipeline and pipeline.is_ready and pipeline.transcript:
        t = pipeline.transcript
        sem = pipeline.retriever.semantic_backend if pipeline.retriever else None
        st.success(
            f"Loaded {len(pipeline.chunks)} chunks · source: {t.source}"
            + (f" · language: {t.language}" if t.language else "")
            + (f" · semantic index: {sem}" if sem else " · semantic index: off (BM25 only)")
        )
        lang = language_label(t.language)
        if t.language is None:
            st.info("Transcript language: unknown.")
        else:
            how = {True: "auto-generated", False: "manually created", None: ""}[t.is_generated]
            detail = f" · {how}" if how else ""
            if t.language_fallback:
                st.warning(f"No English captions were available. Selected caption language: **{lang}**{detail}.")
            else:
                st.info(f"Transcript language: **{lang}**{detail}.")
            if not is_english(t.language):
                st.caption(
                    f"Embedding model: {pipeline.embedding_model_used or 'custom'}. English questions are matched "
                    "to this transcript by meaning (semantic search); BM25 only matches identical words."
                )
        for w in pipeline.warnings:
            st.warning(w)

        with st.form("ask_form"):
            question = st.text_input("Ask a question about this video")
            submitted = st.form_submit_button("Ask")
        if submitted:
            if not question.strip():
                st.warning("Please type a question.")
            else:
                llm = OllamaClient(ollama_url, ollama_model) if answer_mode == "ollama" else None
                pipeline.evidence_config = dataclasses.replace(
                    pipeline.evidence_config, min_semantic_score=float(sem_threshold)
                )
                with st.spinner("Searching the transcript..."):
                    try:
                        st.session_state.last_result = pipeline.ask(
                            question, method=method, top_k=top_k, answer_mode=answer_mode, llm=llm
                        )
                    except Exception as exc:  # last-resort guard so the UI never crashes
                        st.session_state.last_result = None
                        st.error(f"Something went wrong while answering ({type(exc).__name__}): {exc}")

        res: AnswerResult | None = st.session_state.last_result
        if res:
            for w in res.warnings:
                st.warning(w)
            if res.status == "insufficient_evidence":
                st.warning(res.answer_text)
                st.caption(f"Why: {res.evidence.reason}")
                if res.hits:
                    with st.expander("Closest passages (LOW confidence, probably not an answer)"):
                        render_hits(res, t.video_id, "Closest matches")
            elif res.status == "generated":
                st.markdown("### Answer")
                st.markdown(linkify_timestamps(res.answer_text, t.video_id))
                st.caption("Generated by a local model from the passages below; verify using the timestamps.")
                render_hits(res, t.video_id, "Evidence")
            else:
                st.info(res.answer_text)
                render_hits(res, t.video_id, "Relevant passages")

        with st.expander("Full transcript"):
            for seg in t.segments:
                u = timestamp_url(t.video_id, seg.start)
                stamp = f"[{format_timestamp(seg.start)}]({u})" if u else f"`{format_timestamp(seg.start)}`"
                st.markdown(f"{stamp} {seg.text}")
