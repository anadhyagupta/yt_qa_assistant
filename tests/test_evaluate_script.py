import json
import subprocess
import sys

from yt_qa.config import PROJECT_ROOT


def test_evaluation_script_exports_csv_and_json(tmp_path):
    proc = subprocess.run(
        [sys.executable, "scripts/evaluate.py", "--embedder", "hashing", "--k", "1", "3", "--out-dir", str(tmp_path)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "SAMPLE DATA" in proc.stdout
    files = {p.suffix for p in tmp_path.iterdir()}
    assert files == {".csv", ".json"}
    data = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert data["dataset"]["is_sample_data"] is True
    assert {r["method"] for r in data["summary"]} == {"bm25", "semantic", "hybrid"}
    assert all(0.0 <= r["recall@k"] <= 1.0 for r in data["summary"])
