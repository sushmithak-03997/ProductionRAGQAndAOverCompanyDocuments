"""Keeps the README result tables in sync with the files in results/ (idempotent).

  results/metrics.md            -> "Dev suite" table        (python evals/run_evals.py)
  results/heldout/metrics.md    -> "Held-out suite" table   (python evals/run_evals.py --dataset evals/heldout.jsonl --out results/heldout)
  results/sbert, sbert_heldout, llm, llm_heldout (optional extra configurations, each written with --out results/<name>)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
CORE = {"dev-metrics": "results/metrics.md", "heldout-metrics": "results/heldout/metrics.md"}
EXTRA = [
    ("sbert", "Sentence-transformers embeddings (all-MiniLM-L6-v2), extractive generator: dev suite"),
    ("sbert_heldout", "Sentence-transformers embeddings, extractive generator: held-out suite"),
    ("llm", "Sentence-transformers embeddings + hosted LLM generator, LLM-judged faithfulness: dev suite"),
    ("llm_heldout", "Sentence-transformers embeddings + hosted LLM generator: held-out suite"),
]


def replace_block(text: str, name: str, body: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in text or end not in text:
        return text
    a, b = text.index(start) + len(start), text.index(end)
    return text[:a] + "\n" + body.strip() + "\n" + text[b:]


def main():
    text = README.read_text()
    done = []
    for name, rel in CORE.items():
        f = ROOT / rel
        if f.exists():
            text = replace_block(text, name, f.read_text())
            done.append(name)
    parts = [f"### {title}\n\n{(ROOT / 'results' / n / 'metrics.md').read_text().strip()}\n"
             for n, title in EXTRA if (ROOT / "results" / n / "metrics.md").exists()]
    if parts:
        body = ("## Results with other configurations\n\n"
                "Same questions and code path; only the embedder or generator changes (index rebuilt with "
                "`RAG_EMBEDDER=sbert`, and `RAG_LLM=anthropic` where shown). CI keeps using the offline defaults. "
                "Hosted-model runs use `evals/thresholds_llm.yaml`, which relaxes only the latency limit. "
                "Configurations not listed here were not run.\n\n" + "\n".join(parts))
        text = replace_block(text, "extra-results", body)
        done.append("extra-results")
    README.write_text(text)
    print("README.md updated:", ", ".join(done) or "nothing to update")


if __name__ == "__main__":
    main()
