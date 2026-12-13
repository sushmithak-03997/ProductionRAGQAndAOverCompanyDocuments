"""Permission-aware, cited question answering with full tracing.

    python qa_engine.py "What is the daily meal limit when travelling?" --role employee
    python qa_engine.py "What was Q3 revenue?" --role intern --trace

ask(question, user_role) returns exactly the JSON shape from the assignment. Every call also writes a
trace to traces/<trace_id>.json (question, role, filters, retrieved chunks with scores, prompt, answer,
citations, per-stage latency).

Refusals: "restricted" and "not in the documents" produce the SAME response. The restricted chunks are
removed inside retrieval, so the model never sees them and cannot disclose them.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from pathlib import Path

import config
from llm import build_prompt, get_generator
from rag_pipeline import Retriever, split_sentences

MARKER = re.compile(r"\[(\d+)\]")


class QAEngine:
    def __init__(self, index_dir: Path | None = None, generator=None, trace_dir: Path | None = None,
                 retriever: Retriever | None = None):
        self.retriever = retriever or Retriever(index_dir)
        self.generator = generator or get_generator()
        self.trace_dir = Path(trace_dir or config.TRACE_DIR)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _refusal(question, role, trace_id) -> dict:
        return {"question": question, "user_role": role, "answer": config.REFUSAL, "citations": [],
                "grounded": False, "trace_id": trace_id}

    def get_trace(self, trace_id: str) -> dict:
        return json.loads((self.trace_dir / f"{trace_id}.json").read_text())

    @staticmethod
    def _verify(answer: str, n_sources: int) -> tuple[bool, list[int]]:
        """Every sentence must carry >=1 citation marker and every marker must point at a real source."""
        sentences = split_sentences(answer)
        if not sentences:
            return False, []
        used: list[int] = []
        for s in sentences:
            refs = [int(m) for m in MARKER.findall(s)]
            if not refs or any(r < 1 or r > n_sources for r in refs):
                return False, []
            used += [r for r in refs if r not in used]
        return True, used

    # ------------------------------------------------------------------ main entry point
    def ask(self, question: str, user_role: str) -> dict:
        trace_id = f"tr_{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()
        lat: dict[str, float] = {}
        trace = {"trace_id": trace_id, "question": question, "user_role": user_role, "filters": None,
                 "retrieved": [], "prompt": None, "raw_answer": None, "answer": None, "citations": [],
                 "decision": None, "latency_ms": lat}

        def finish(result: dict, decision: str) -> dict:
            lat["total"] = round((time.perf_counter() - t_start) * 1000, 3)
            trace.update(answer=result["answer"], citations=result["citations"], decision=decision)
            trace["latency_ms"] = {k: round(v, 3) for k, v in lat.items()}
            (self.trace_dir / f"{trace_id}.json").write_text(json.dumps(trace, indent=2))
            return result

        # 1) retrieval with the access filter applied inside both search legs
        res = self.retriever.search(question, user_role, k=config.TOP_K)
        lat.update(res.timings_ms)
        trace["filters"] = res.filters
        trace["n_accessible_chunks"] = res.n_accessible_chunks
        trace["retrieved"] = [{**h, "heading_path": self.retriever.chunks[h["chunk_id"]].heading_path} for h in res.hits]

        # 2) decline before calling the model when retrieval does not support the question
        t = time.perf_counter()
        support = self.retriever.support(question, user_role, [h["chunk_id"] for h in res.hits])
        lat["gate"] = (time.perf_counter() - t) * 1000
        trace["support_score"] = round(support, 4)
        if not res.hits or support < config.MIN_SUPPORT:
            return finish(self._refusal(question, user_role, trace_id), "refused:insufficient_support")

        # 3) prompt contains only chunks the role is allowed to read
        t = time.perf_counter()
        sources = []
        for i, h in enumerate(res.hits, 1):
            c = self.retriever.chunks[h["chunk_id"]]
            sources.append({"ref": i, "doc_id": c.doc_id, "chunk_id": c.chunk_id, "title": c.title,
                            "heading_path": c.heading_path, "text": c.text, "kind": c.kind})
        prompt = build_prompt(question, sources)
        trace["prompt"] = prompt
        lat["prompt"] = (time.perf_counter() - t) * 1000

        # 4) generate
        t = time.perf_counter()
        raw = self.generator.generate(question, sources)
        lat["llm"] = (time.perf_counter() - t) * 1000
        trace["raw_answer"] = raw
        if raw.strip().rstrip(".") == config.REFUSAL.rstrip("."):
            return finish(self._refusal(question, user_role, trace_id), "refused:model")

        # 5) verify citations in code; uncited / invalid claims => treated as ungrounded
        t = time.perf_counter()
        ok, used = self._verify(raw, len(sources))
        lat["verify"] = (time.perf_counter() - t) * 1000
        if not ok:
            return finish(self._refusal(question, user_role, trace_id), "refused:citation_check_failed")

        renum = {old: new for new, old in enumerate(used, 1)}      # contiguous refs in order of first use
        answer = MARKER.sub(lambda m: f"[{renum[int(m.group(1))]}]", raw.strip())
        citations = []
        for old in used:
            s = sources[old - 1]
            citations.append({"ref": renum[old], "doc_id": s["doc_id"], "title": s["title"],
                              "chunk_id": s["chunk_id"], "excerpt": s["text"][:240]})
        result = {"question": question, "user_role": user_role, "answer": answer, "citations": citations,
                  "grounded": True, "trace_id": trace_id}
        return finish(result, "answered")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--role", default="employee", choices=config.ROLES)
    ap.add_argument("--trace", action="store_true", help="also print the full trace")
    a = ap.parse_args()
    eng = QAEngine()
    out = eng.ask(a.question, a.role)
    print(json.dumps(out, indent=2))
    if a.trace:
        print(json.dumps(eng.get_trace(out["trace_id"]), indent=2))


if __name__ == "__main__":
    main()
