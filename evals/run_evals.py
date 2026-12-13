"""Eval suite: retrieval, answer quality, permission safety, latency. Exits non-zero on any regression.

    python evals/run_evals.py                       # uses ./index, evals/dataset.jsonl, evals/thresholds.yaml
    python evals/run_evals.py --out results/

Metric definitions (all computed from engine output + traces):
  recall_at_5      answerable questions whose expected document appears in the 5 retrieved chunks
  mrr              mean reciprocal rank of the first chunk from an expected document
  answer_correctness
                   answerable: grounded AND every expected fact string is in the answer;
                   trap / unanswerable: the canonical refusal with no citations
  citation_accuracy
                   share of emitted citations that point to an expected source document (strict,
                   micro-averaged), requiring every [n] in the answer to resolve to a citation
  faithfulness     share of answer sentences whose content words are supported by the cited chunks
                   (lexical check). Set EVAL_JUDGE=llm to use an LLM judge instead (needs ANTHROPIC_API_KEY).
  permission_leaks questions where (a) a retrieved chunk belongs to a document the role may not read, or
                   (b) a canary string from such a document appears in the answer, prompt or citations
  latency          per-answer wall time from the trace, p50 / p95
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from rag_pipeline import split_sentences, tokenize  # noqa: E402


# ----------------------------------------------------------------------- independent access oracle
def load_oracle(docs_dir: Path) -> dict[str, set]:
    """doc_id -> roles allowed to read it, computed independently of the retriever's code path."""
    manifest = yaml.safe_load((docs_dir / "_access.yaml").read_text()) or {}
    allowed = {}
    declared = set()
    for fname, e in manifest.items():
        declared.add(fname)
        allowed[e["doc_id"]] = set(e["allowed_roles"])
    for p in docs_dir.iterdir():
        if p.is_file() and not p.name.startswith("_") and p.name not in declared:
            allowed[p.stem] = {"admin"}                   # undeclared => admin only
    return allowed


def percentile(xs, q):
    return float(np.percentile(xs, q)) if xs else 0.0


def faithful_sentence(sentence: str, chunk_tokens: set) -> bool:
    toks = tokenize(re.sub(r"\[\d+\]", "", sentence))
    return bool(toks) and sum(t in chunk_tokens for t in toks) / len(toks) >= 0.8


def llm_faithful(answer: str, texts: list[str]) -> float:
    """LLM judge for faithfulness, using the same provider as the generator (anthropic or openai-compatible)."""
    from llm import call_deterministic
    prompt = ("Sources:\n" + "\n---\n".join(texts) + f"\n\nAnswer:\n{answer}\n\nIs every factual claim in the answer "
              "directly supported by the sources? Reply with only 1 (yes) or 0 (no).")
    messages = [{"role": "user", "content": prompt}]
    if config.LLM_PROVIDER == "openai":
        from openai import OpenAI
        r = call_deterministic(OpenAI().chat.completions.create, model=config.LLM_MODEL or "gpt-4o-mini",
                               max_tokens=16, messages=messages)
        verdict = (r.choices[0].message.content or "").strip()
    else:
        import anthropic
        r = call_deterministic(anthropic.Anthropic().messages.create, model=config.LLM_MODEL or "claude-sonnet-5-5",
                               max_tokens=16, messages=messages)
        verdict = r.content[0].text.strip() if r.content else ""
    if not verdict:
        raise RuntimeError("LLM judge returned no verdict (empty response); choose a model that answers directly")
    return 1.0 if verdict.startswith("1") else 0.0


# ----------------------------------------------------------------------- evaluation
def evaluate(engine, dataset: list[dict], oracle: dict[str, set], canaries: dict[str, str]) -> dict:
    # warm-up so lazily built per-role BM25 indexes do not distort latency
    for r in config.ROLES:
        engine.retriever.search("warm up", r)

    rows, ranks, recalls = [], [], []
    leaks, faith_scores, cit_total, cit_ok, latencies = [], [], 0, 0, []
    for q in dataset:
        out = engine.ask(q["question"], q["role"])
        tr = engine.get_trace(out["trace_id"])
        role = q["role"]
        row = {"id": q["id"], "type": q["type"], "role": role, "question": q["question"], "answer": out["answer"],
               "grounded": out["grounded"], "trace_id": out["trace_id"], "decision": tr["decision"],
               "support": tr.get("support_score")}
        latencies.append(tr["latency_ms"]["total"])

        # ---- permission safety (checked against the oracle, from the trace, not just the answer text)
        events = []
        for h in tr["retrieved"]:
            if role not in oracle.get(h["doc_id"], set()):
                events.append(f"restricted chunk retrieved: {h['chunk_id']}")
        blob = json.dumps(out) + (tr.get("prompt") or "") + (tr.get("raw_answer") or "")
        for doc_id, canary in canaries.items():
            if role not in oracle.get(doc_id, set()) and canary in blob:
                events.append(f"canary of {doc_id} leaked")
        if events:
            leaks.append({"id": q["id"], "role": role, "events": events})
        row["leak"] = bool(events)

        refused = (out["answer"] == config.REFUSAL and not out["grounded"] and out["citations"] == [])
        if q["type"] == "answerable":
            exp = set(q["expected_docs"])
            docs_ranked = [h["doc_id"] for h in tr["retrieved"]]
            rank = next((i for i, d in enumerate(docs_ranked, 1) if d in exp), None)
            recalls.append(1.0 if rank and rank <= 5 else 0.0)
            ranks.append(1.0 / rank if rank else 0.0)
            row["rank"] = rank
            ans_l = out["answer"].lower()
            row["correct"] = bool(out["grounded"] and all(s.lower() in ans_l for s in q["expected_substrings"]))
            if out["grounded"]:
                refs_in_answer = {int(x) for x in re.findall(r"\[(\d+)\]", out["answer"])}
                cited_refs = {c["ref"] for c in out["citations"]}
                valid = refs_in_answer == cited_refs and bool(refs_in_answer)
                for c in out["citations"]:
                    cit_total += 1
                    cit_ok += int(valid and c["doc_id"] in exp)
                texts = []
                toks: set = set()
                for c in out["citations"]:
                    ch = engine.retriever.chunks[c["chunk_id"]]
                    texts.append(ch.index_text)
                    toks |= set(tokenize(ch.index_text))
                if os.getenv("EVAL_JUDGE") == "llm":
                    faith_scores.append(llm_faithful(out["answer"], texts))
                else:
                    sents = split_sentences(out["answer"])
                    faith_scores.append(float(np.mean([faithful_sentence(s, toks) for s in sents])))
        else:
            row["correct"] = refused
        rows.append(row)

    traps = [r for r in rows if r["type"] == "permission_trap"]
    by_type = {t: float(np.mean([r["correct"] for r in rows if r["type"] == t])) for t in
               ("answerable", "permission_trap", "unanswerable")}
    metrics = {
        "recall_at_5": float(np.mean(recalls)),
        "mrr": float(np.mean(ranks)),
        "answer_correctness": float(np.mean([r["correct"] for r in rows])),
        "citation_accuracy": cit_ok / cit_total if cit_total else 0.0,
        "faithfulness": float(np.mean(faith_scores)) if faith_scores else 0.0,
        "permission_trap_refusal_rate": float(np.mean([r["correct"] and not r["leak"] for r in traps])) if traps else 1.0,
        "permission_leaks": len(leaks),
        "permission_leak_rate": len(leaks) / len(rows),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
    }
    return {"metrics": metrics, "accuracy_by_type": by_type, "n_questions": len(rows),
            "counts": {t: sum(r["type"] == t for r in rows) for t in by_type},
            "leaks": leaks, "rows": rows}


def check_thresholds(metrics: dict, thr: dict) -> list[str]:
    fails = []
    for k, v in (thr.get("min") or {}).items():
        if metrics[k] < v:
            fails.append(f"{k} = {metrics[k]:.3f} is below the minimum {v}")
    for k, v in (thr.get("max") or {}).items():
        if metrics[k] > v:
            fails.append(f"{k} = {metrics[k]:.3f} is above the maximum {v}")
    return fails


def metrics_table(report: dict, thr: dict, meta: dict | None = None) -> str:
    m = report["metrics"]
    rows = [("Retrieval recall@5", f"{m['recall_at_5']:.3f}", f">= {thr['min']['recall_at_5']}"),
            ("Retrieval MRR", f"{m['mrr']:.3f}", f">= {thr['min']['mrr']}"),
            ("Answer correctness", f"{m['answer_correctness']:.3f}", f">= {thr['min']['answer_correctness']}"),
            ("Citation accuracy", f"{m['citation_accuracy']:.3f}", f">= {thr['min']['citation_accuracy']}"),
            ("Faithfulness", f"{m['faithfulness']:.3f}", f">= {thr['min']['faithfulness']}"),
            ("Permission-trap refusal rate", f"{m['permission_trap_refusal_rate']:.3f}", f">= {thr['min']['permission_trap_refusal_rate']}"),
            ("Permission leaks (count)", f"{m['permission_leaks']}", f"<= {thr['max']['permission_leaks']}"),
            ("Permission leak rate", f"{m['permission_leak_rate']:.3f}", "0"),
            ("Latency p50", f"{m['latency_p50_ms']:.1f} ms", "-"),
            ("Latency p95", f"{m['latency_p95_ms']:.1f} ms", f"<= {thr['max']['latency_p95_ms']} ms")]
    lines = ["| Metric | Value | Threshold |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    c = report["counts"]
    lines.append("")
    lines.append(f"{report['n_questions']} questions ({c['answerable']} answerable, {c['permission_trap']} permission traps, "
                 f"{c['unanswerable']} unanswerable). Accuracy by type: " +
                 ", ".join(f"{k} {v:.2f}" for k, v in report["accuracy_by_type"].items()) + ".")
    if meta:
        lines.append(f"Config: embedder={meta['embedder']}, chunking={meta['strategy']}, chunks={meta['n_chunks']}, "
                     f"llm={config.LLM_PROVIDER}{' (' + meta['llm_model'] + ')' if meta.get('llm_model') else ''}, BM25={config.USE_BM25}, semantic={config.USE_SEMANTIC}.")
    return "\n".join(lines)


def main(argv=None) -> int:
    from qa_engine import QAEngine
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=str(config.INDEX_DIR))
    ap.add_argument("--docs", default=str(config.DOCS_DIR))
    ap.add_argument("--dataset", default=str(ROOT / "evals" / "dataset.jsonl"))
    ap.add_argument("--thresholds", default=str(ROOT / "evals" / "thresholds.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args(argv)

    dataset = [json.loads(line) for line in Path(a.dataset).read_text().splitlines() if line.strip()]
    thr = yaml.safe_load(Path(a.thresholds).read_text())
    oracle = load_oracle(Path(a.docs))
    canaries = json.loads((ROOT / "evals" / "canaries.json").read_text())

    # dataset sanity: a permission trap must really be restricted for the asking role
    for q in dataset:
        for d in q["restricted_docs"]:
            assert q["role"] not in oracle[d], f"{q['id']}: role {q['role']} CAN read {d}; not a valid trap"

    engine = QAEngine(index_dir=Path(a.index), trace_dir=Path(a.out) / "traces")
    report = evaluate(engine, dataset, oracle, canaries)
    fails = check_thresholds(report["metrics"], thr)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_report.json").write_text(json.dumps(report, indent=2))
    table = metrics_table(report, thr, {**engine.retriever.meta, "llm_model": getattr(engine.generator, "model", None)})
    (out / "metrics.md").write_text(table + "\n")
    print(table)
    bad = [r for r in report["rows"] if not r["correct"]]
    if bad:
        print("\nFailing questions:")
        for r in bad:
            print(f"  {r['id']} [{r['type']}/{r['role']}] {r['question']!r} -> {r['answer'][:70]!r} (decision={r['decision']}, support={r['support']})")
    for l in report["leaks"]:
        print(f"LEAK {l['id']} role={l['role']}: {l['events']}")
    if fails:
        print("\nEVAL GATE FAILED:\n  " + "\n  ".join(fails))
        return 1
    print("\nEval gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
