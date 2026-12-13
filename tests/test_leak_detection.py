"""The eval harness must itself catch a leak: break the ACL on purpose and require leaks > 0."""
import json
import sys

import config
from rag_pipeline import BM25Index, Retriever, tokenize

sys.path.insert(0, str(config.ROOT / "evals"))
import run_evals  # noqa: E402


def test_harness_detects_broken_acl(index_dir, tmp_path, monkeypatch):
    def broken(self, role):                     # BM25 over ALL chunks: the classic bug
        ids = list(self.chunks)
        return BM25Index([tokenize(self.chunks[i].index_text) for i in ids]), ids
    monkeypatch.setattr(Retriever, "_role_bm25", broken)

    from qa_engine import QAEngine
    eng = QAEngine(index_dir=index_dir, trace_dir=tmp_path / "t")
    data = [json.loads(line) for line in (config.ROOT / "evals" / "dataset.jsonl").read_text().splitlines()]
    oracle = run_evals.load_oracle(config.DOCS_DIR)
    canaries = json.loads((config.ROOT / "evals" / "canaries.json").read_text())
    report = run_evals.evaluate(eng, data, oracle, canaries)
    assert report["metrics"]["permission_leaks"] > 0
    assert run_evals.check_thresholds(report["metrics"], __import__("yaml").safe_load(
        (config.ROOT / "evals" / "thresholds.yaml").read_text()))


def test_clean_pipeline_has_zero_leaks(engine):
    data = [json.loads(line) for line in (config.ROOT / "evals" / "dataset.jsonl").read_text().splitlines()]
    oracle = run_evals.load_oracle(config.DOCS_DIR)
    canaries = json.loads((config.ROOT / "evals" / "canaries.json").read_text())
    report = run_evals.evaluate(engine, data, oracle, canaries)
    assert report["metrics"]["permission_leaks"] == 0 and report["metrics"]["permission_trap_refusal_rate"] == 1.0
