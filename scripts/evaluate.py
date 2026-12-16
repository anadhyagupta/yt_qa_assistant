"""Compare BM25, semantic, and hybrid-RRF retrieval on the same questions and transcripts.

Examples (run from the project root, venv active):
    python scripts/evaluate.py                       # real embedding model (needs one-time download)
    python scripts/evaluate.py --embedder hashing    # offline smoke test (NOT semantic!)
    python scripts/evaluate.py --embedder none       # BM25 only
    python scripts/evaluate.py --dataset path/to/your_dataset.json --k 1 3 5 10

Outputs (in --out-dir, default results/):
    eval_<timestamp>_summary.csv        method x k aggregate metrics
    eval_<timestamp>_per_question.csv   one row per question x method
    eval_<timestamp>.json               everything above + config + library versions
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from yt_qa.answering import assess_evidence  # noqa: E402
from yt_qa.chunking import build_chunks  # noqa: E402
from yt_qa.config import ChunkConfig, EvidenceConfig, RESULTS_DIR, SAMPLE_DATASET_PATH  # noqa: E402
from yt_qa.metrics import first_relevant_rank, hit_at_k, mean, recall_at_k, reciprocal_rank_at_k  # noqa: E402
from yt_qa.retrieval import HashingEmbedder, Retriever, get_default_embedder, resolve_embedding_model  # noqa: E402
from yt_qa.transcript import load_transcript_file  # noqa: E402


def lib_versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for pkg in ("rank-bm25", "sentence-transformers", "faiss-cpu", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def build_embedder(kind: str, model: str = "english"):
    if kind == "none":
        return None, None
    if kind == "hashing":
        return HashingEmbedder(), None
    try:
        return get_default_embedder(resolve_embedding_model(model)), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def run(args: argparse.Namespace) -> dict:
    dataset_path = resolve(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    ks = sorted(set(args.k))
    max_k = max(ks)
    chunk_cfg = ChunkConfig(args.chunk_seconds, args.chunk_words, args.chunk_overlap)
    ev_cfg = EvidenceConfig()

    embedder, embed_error = build_embedder(args.embedder, args.embedding_model)
    notes: list[str] = []
    if embed_error:
        notes.append(f"Embedding model failed to load ({embed_error}); semantic and hybrid were NOT evaluated.")

    retrievers: dict[str, Retriever] = {}
    total_chunks = 0
    for video in dataset["videos"]:
        transcript = load_transcript_file(resolve(video["transcript_file"]))
        chunks = build_chunks(transcript, video_id=video["video_id"], config=chunk_cfg)
        total_chunks += len(chunks)
        r = Retriever(chunks, embedder=embedder, rrf_k=args.rrf_k, candidate_pool=max(30, max_k))
        if embedder is not None and not r.semantic_available:
            notes.append(f"Semantic index failed for {video['video_id']}: {r.semantic_error}")
        retrievers[video["video_id"]] = r

    semantic_ok = all(r.semantic_available for r in retrievers.values())
    methods = ["bm25"] + (["semantic", "hybrid"] if semantic_ok else [])

    per_question: list[dict] = []
    abstention = {m: {"unanswerable": 0, "wrongly_accepted": 0} for m in methods}
    for q in dataset["questions"]:
        retriever = retrievers[q["video_id"]]
        spans = [(s["start"], s["end"]) for s in q.get("relevant_spans", [])]
        for method in methods:
            hits = retriever.search(q["question"], k=max_k, method=method)
            ranked = [(h.chunk.start, h.chunk.end) for h in hits]
            if q.get("answerable", True):
                row = {
                    "question_id": q["id"],
                    "video_id": q["video_id"],
                    "question": q["question"],
                    "method": method,
                    "question_language": q.get("question_language", ""),
                    "first_relevant_rank": first_relevant_rank(ranked, spans),
                    "retrieved_chunk_starts": " ".join(str(int(s)) for s, _ in ranked),
                }
                for k in ks:
                    row[f"hit@{k}"] = hit_at_k(ranked, spans, k)
                    row[f"recall@{k}"] = recall_at_k(ranked, spans, k)
                    row[f"mrr@{k}"] = reciprocal_rank_at_k(ranked, spans, k)
                per_question.append(row)
            else:
                abstention[method]["unanswerable"] += 1
                if assess_evidence(q["question"], hits[:5], ev_cfg).sufficient:
                    abstention[method]["wrongly_accepted"] += 1

    summary: list[dict] = []
    languages = sorted({r["question_language"] for r in per_question if r["question_language"]})
    groups = ["all"] + (languages if len(languages) > 1 else [])
    for method in methods:
        for group in groups:
            rows = [
                r for r in per_question
                if r["method"] == method and (group == "all" or r["question_language"] == group)
            ]
            for k in ks:
                summary.append(
                    {
                        "method": method,
                        "question_language": group,
                        "k": k,
                        "n_questions": len(rows),
                        "recall@k": round(mean([r[f"recall@{k}"] for r in rows]), 4),
                        "hit@k": round(mean([r[f"hit@{k}"] for r in rows]), 4),
                        "mrr@k": round(mean([r[f"mrr@{k}"] for r in rows]), 4),
                    }
                )

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "path": str(dataset_path),
            "name": dataset.get("dataset_name"),
            "is_sample_data": dataset.get("is_sample_data", False),
            "notice": dataset.get("notice"),
            "n_answerable": sum(1 for q in dataset["questions"] if q.get("answerable", True)),
            "n_unanswerable": sum(1 for q in dataset["questions"] if not q.get("answerable", True)),
            "n_chunks_total": total_chunks,
        },
        "config": {
            "k_values": ks,
            "methods": methods,
            "embedder": embedder.name if embedder else None,
            "chunking": vars(chunk_cfg) if hasattr(chunk_cfg, "__dict__") else str(chunk_cfg),
            "rrf_k": args.rrf_k,
            "evidence_thresholds": {
                "min_term_coverage": ev_cfg.min_term_coverage,
                "min_semantic_score": ev_cfg.min_semantic_score,
            },
            "libraries": lib_versions(),
        },
        "metric_definitions": "See yt_qa/metrics.py. Relevance = chunk time interval overlaps a gold span.",
        "notes": notes,
        "summary": summary,
        "abstention_on_unanswerable": abstention,
        "per_question": per_question,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as fh:  # utf-8-sig: Excel on Windows shows Hindi correctly
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_report(result: dict) -> None:
    ds = result["dataset"]
    print(f"\nDataset: {ds['name']}")
    if ds["is_sample_data"]:
        print("** SAMPLE DATA: tiny and hand-written; do not treat these numbers as research findings. **")
    print(f"Embedder: {result['config']['embedder']}   Chunks: {ds['n_chunks_total']}   "
          f"Answerable Qs: {ds['n_answerable']}   Unanswerable Qs: {ds['n_unanswerable']}")
    for note in result["notes"]:
        print("NOTE:", note)
    print(f"\n{'method':<10}{'q-lang':<8}{'k':>4}{'Recall@k':>11}{'Hit@k':>9}{'MRR@k':>9}{'n':>5}")
    for row in result["summary"]:
        print(
            f"{row['method']:<10}{row['question_language']:<8}{row['k']:>4}{row['recall@k']:>11.3f}"
            f"{row['hit@k']:>9.3f}{row['mrr@k']:>9.3f}{row['n_questions']:>5}"
        )
    print("\nEvidence gate on unanswerable questions (lower 'wrongly accepted' is better):")
    for method, stats in result["abstention_on_unanswerable"].items():
        print(f"  {method:<9} {stats['wrongly_accepted']}/{stats['unanswerable']} wrongly accepted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=str(SAMPLE_DATASET_PATH.relative_to(PROJECT_ROOT)))
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--embedder", choices=["sentence-transformers", "hashing", "none"],
                        default="sentence-transformers")
    parser.add_argument("--embedding-model", default="english",
                        help="english (default), multilingual, or a Sentence Transformers model name. "
                             "Use 'multilingual' for datasets with Hindi transcripts. "
                             "One model is shared by all videos in a run.")
    parser.add_argument("--chunk-seconds", type=float, default=ChunkConfig().max_seconds)
    parser.add_argument("--chunk-words", type=int, default=ChunkConfig().max_words)
    parser.add_argument("--chunk-overlap", type=int, default=ChunkConfig().overlap_segments)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = parser.parse_args()

    if args.embedding_model.lower() == "auto":
        parser.error("--embedding-model auto is not supported here; choose english or multilingual.")
    result = run(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    write_csv(out_dir / f"eval_{stamp}_summary.csv", result["summary"])
    write_csv(out_dir / f"eval_{stamp}_per_question.csv", result["per_question"])
    (out_dir / f"eval_{stamp}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print_report(result)
    print(f"\nSaved results to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
