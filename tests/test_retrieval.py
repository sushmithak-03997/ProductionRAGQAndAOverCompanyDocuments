import json

import config
from rag_pipeline import rrf

DATA = [json.loads(line) for f in ("dataset.jsonl", "heldout.jsonl")
        for line in (config.ROOT / "evals" / f).read_text().splitlines()]
CANARIES = json.loads((config.ROOT / "evals" / "canaries.json").read_text())


def test_rrf_math_and_order():
    s = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert abs(s["a"] - (1 / 61 + 1 / 62)) < 1e-12 and abs(s["b"] - (1 / 62 + 1 / 61)) < 1e-12
    assert s["a"] > s["c"] and s["c"] > s["d"] * 0.99
    top = sorted(rrf([["x", "y"], ["y", "x"], ["y", "z"]]).items(), key=lambda t: -t[1])
    assert top[0][0] == "y"


def test_every_hit_is_readable_by_the_role_for_every_question_and_mode(retriever):
    for q in DATA:
        for role in config.ROLES:
            for mode in ("hybrid", "semantic", "bm25"):
                for h in retriever.search(q["question"], role, k=10, mode=mode).hits:
                    assert role in retriever.chunks[h["chunk_id"]].allowed_roles, (q["id"], role, mode, h)


def test_canary_search_never_returns_restricted_chunks(retriever):
    access = {c.doc_id: set(c.allowed_roles) for c in retriever.chunks.values()}
    for doc_id, canary in CANARIES.items():
        for role in config.ROLES:
            for h in retriever.search(canary, role, k=10).hits:
                assert role in access[h["doc_id"]]


def test_hybrid_returns_k5_with_both_scores(retriever):
    res = retriever.search("What is the daily meal limit when travelling?", "employee")
    assert len(res.hits) == 5 and res.hits[0]["doc_id"] == "hr_travel_policy"
    assert res.hits[0]["semantic"] is not None and res.hits[0]["bm25"] is not None
    assert res.filters["chroma_where"] == {"role_employee": True}
