"""Central configuration and default constants."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache"
SAMPLE_TRANSCRIPTS_DIR = DATA_DIR / "sample_transcripts"
SAMPLE_DATASET_PATH = DATA_DIR / "eval" / "sample_eval_dataset.json"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # English-only, ~90 MB
# Multilingual (50+ languages incl. Hindi), ~0.5 GB. Used for non-English transcripts.
DEFAULT_MULTILINGUAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"
DEFAULT_LANGUAGES = ("en", "en-US", "en-GB")
RRF_K = 60


@dataclass(frozen=True)
class ChunkConfig:
    """How transcript segments are merged into searchable chunks."""

    max_seconds: float = 45.0
    max_words: int = 120
    overlap_segments: int = 1


@dataclass(frozen=True)
class EvidenceConfig:
    """Heuristic thresholds for 'is there enough evidence to answer?'.

    These are simple, UNTUNED heuristics. Adjust them using your own data.
    """

    top_n_check: int = 3  # look at the best N retrieved chunks
    min_term_coverage: float = 0.6  # share of question keywords found in one chunk
    min_semantic_score: float = 0.35  # cosine similarity (normalised embeddings)
