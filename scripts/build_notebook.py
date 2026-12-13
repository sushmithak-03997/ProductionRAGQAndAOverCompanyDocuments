"""Builds and executes notebooks/rag_experiments.ipynb (so all outputs in the notebook are real)."""
import nbformat as nbf
from nbclient import NotebookClient
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))      # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s))        # noqa: E731

md("""# RAG experiments: chunking, hybrid search, and one real failure

All numbers below are produced by running this notebook against the repo's own pipeline
(offline `lsa` embeddings, 35 documents, 80 structure-aware chunks).
**Read the caveats**: the corpus is small and synthetic, so several comparisons saturate. Where that happens
the notebook says so rather than claiming a win.""")

code('''import os, sys, json, tempfile, warnings
os.environ["ANONYMIZED_TELEMETRY"] = "False"
warnings.filterwarnings("ignore")
ROOT = os.path.abspath("..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "evals"))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, Image
import config
from docparse import parse_document, structure_chunks, fixed_chunks, table_to_text
from rag_pipeline import ingest, Retriever, load_chunks
import run_evals
from qa_engine import QAEngine

load = lambda f: [json.loads(l) for l in open(os.path.join(ROOT, "evals", f))]
DEV, HELD = load("dataset.jsonl"), load("heldout.jsonl")
ANS = [q for q in DEV + HELD if q["type"] == "answerable"]
print(f"dev questions: {len(DEV)}  held-out questions: {len(HELD)}  answerable (both): {len(ANS)}")
print("documents:", len(list(config.DOCS_DIR.glob('*.*'))) - 1)''')

md("""## 1. Structure-aware vs fixed-size chunking

Three indexes are built from the same documents: **structure-aware** (headings, sections, tables), **fixed 500 chars** (50 overlap),
and **fixed 200 chars** as a stress case (small windows are common in naive pipelines).
Two kinds of evidence:

* *chunk quality* metrics that do not depend on the retrieval being hard: how many tables are cut in pieces, how many chunks mix two sections;
* *retrieval* metrics: does a top-K chunk contain the gold fact string, and the right document (hybrid search, role `admin` so all 80 chunks compete).""")

code('''tmp = tempfile.mkdtemp()
variants = {"structure": ("structure", {}), "fixed-500": ("fixed", {"size": 500}), "fixed-200": ("fixed", {"size": 200})}
idx = {}
for name, (strategy, kw) in variants.items():
    idx[name] = os.path.join(tmp, name)
    ingest(config.DOCS_DIR, idx[name], strategy=strategy, **kw)
print({k: Retriever(v).meta["n_chunks"] for k, v in idx.items()})''')

code('''# --- chunk-quality metrics, computed directly from the parsed documents
docs = [p for p in sorted(config.DOCS_DIR.glob("*.*")) if p.name != "_access.yaml"]

def section_map(blocks):
    """(section path, snippet) for each body block, used to detect chunks that mix sections."""
    stack, out = [], []
    for b in blocks:
        if b.kind == "heading":
            while stack and stack[-1][0] >= b.level: stack.pop()
            stack.append((b.level, b.text))
        else:
            txt = table_to_text(b.rows) if b.kind == "table" else b.text
            out.append((" > ".join(t for _, t in stack), txt[:25], b.kind == "table", txt))
    return out

def quality(name):
    chunks = Retriever(idx[name]).chunks.values()
    by_doc = {}
    for c in chunks: by_doc.setdefault(c.doc_id, []).append(c.text)
    tables = intact = mixed = total = 0
    for p in docs:
        blocks = parse_document(p)
        sm = section_map(blocks)
        doc_id = p.stem
        texts = by_doc.get(doc_id, [])
        for t in [x for x in sm if x[2]]:
            tables += 1
            lines = [l.strip() for l in t[3].split("\\n")]
            intact += any(all(l in ch for l in lines) for ch in texts)
        for ch in texts:
            total += 1
            secs = {s for s, snip, *_ in sm if snip in ch}
            mixed += len(secs) > 1
    sizes = [len(c.text) for c in chunks]
    return {"chunks": len(sizes), "mean_chars": round(np.mean(sizes)), "tables_kept_whole": f"{intact}/{tables}",
            "chunks_mixing_sections": f"{mixed}/{total}", "chunks_with_heading_path": f"{sum(bool(c.heading_path) for c in chunks)}/{len(sizes)}"}

qdf = pd.DataFrame({n: quality(n) for n in idx}).T
display(qdf)''')

code('''def fact_hit(r, res, q):
    return any(all(s.lower() in r.chunks[h["chunk_id"]].text.lower() for s in q["expected_substrings"]) for h in res.hits)

rows = []
for name in idx:
    r = Retriever(idx[name])
    for K in (1, 3, 5):
        doc, fact = [], []
        for q in ANS:
            res = r.search(q["question"], "admin", k=K)
            doc.append(any(h["doc_id"] in q["expected_docs"] for h in res.hits)); fact.append(fact_hit(r, res, q))
        rows.append({"chunking": name, "K": K, "doc_recall": round(np.mean(doc), 3), "fact_in_chunk_recall": round(np.mean(fact), 3)})
cdf = pd.DataFrame(rows).pivot(index="chunking", columns="K", values=["doc_recall", "fact_in_chunk_recall"])
display(cdf)''')

code('''# --- end-to-end dev suite for each chunking strategy
oracle = run_evals.load_oracle(config.DOCS_DIR)
canaries = json.load(open(os.path.join(ROOT, "evals", "canaries.json")))
e2e = {}
for name in idx:
    eng = QAEngine(index_dir=idx[name], trace_dir=os.path.join(tmp, "tr_" + name))
    m = run_evals.evaluate(eng, DEV, oracle, canaries)["metrics"]
    e2e[name] = {k: round(m[k], 3) for k in ("recall_at_5", "mrr", "answer_correctness", "citation_accuracy", "faithfulness", "permission_leaks")}
display(pd.DataFrame(e2e).T)''')

md("""**Reading section 1.** The chunk-quality table is where the strategies separate: fixed windows cut tables apart and glue
neighbouring sections together, and they carry no heading path. Concretely: structure-aware chunking keeps 7/7 tables whole, never mixes sections (0/80 chunks)
and gives every chunk a heading path. Fixed-500 keeps the tables whole only by luck of the window (7/7) but mixes two sections in 31 of its 37 chunks, and has no heading paths.
Fixed-200 cuts 4 of the 7 tables in pieces.

Now the retrieval and end-to-end tables: the effect on *answering* is almost nil. The only measurable loss is fixed-200 at K=1 (doc recall 0.971 vs 1.0, one question);
everything else is tied at 1.0. Documents here are only a few hundred characters long, so even a 500-char window usually still contains the answer.
The honest conclusion is that structure-aware chunking is *cleaner* here and avoids the table-splitting failure, but this dataset cannot show that it *answers better*.
That advantage should appear on longer documents with big tables, which this synthetic corpus does not have.""")

md("""## 2. Semantic-only vs keyword-only vs hybrid

Recall@K = share of the 35 answerable questions (dev + held-out) with a chunk from the expected document in the top K.
First with each question's own role, then as `admin` (all 80 chunks compete, a harder setting).""")

code('''r = Retriever(idx["structure"])
def table(role_mode):
    out = {}
    for mode in ("semantic", "bm25", "hybrid"):
        rec = {K: [] for K in (1, 3, 5, 10)}; rr = []
        for q in ANS:
            role = q["role"] if role_mode == "own" else "admin"
            res = r.search(q["question"], role, k=10, mode=mode)
            docs = [h["doc_id"] for h in res.hits]
            rank = next((i for i, d in enumerate(docs, 1) if d in q["expected_docs"]), None)
            for K in rec: rec[K].append(bool(rank and rank <= K))
            rr.append(1 / rank if rank else 0)
        out[mode] = {**{f"recall@{K}": round(np.mean(v), 3) for K, v in rec.items()}, "MRR": round(np.mean(rr), 3)}
    return pd.DataFrame(out).T
print("Each question asked as its own role:"); display(table("own"))
print("Asked as admin (every chunk is a candidate):"); display(table("admin"))''')

code('''# Per-question view of where the legs disagree (own role, K=5)
dis = []
for q in ANS:
    res = {m: [h["doc_id"] for h in r.search(q["question"], q["role"], k=5, mode=m).hits] for m in ("semantic", "bm25", "hybrid")}
    first = {m: next((i for i, d in enumerate(v, 1) if d in q["expected_docs"]), None) for m, v in res.items()}
    if len(set(first.values())) > 1:
        dis.append({"question": q["question"], **{f"rank_{m}": v for m, v in first.items()}})
display(pd.DataFrame(dis) if dis else "no question where the three modes rank the gold document differently")''')

md("""**Reading section 2.** Be careful with these tables. Asked as their own role, all three modes score 1.0 at every K. As admin (all 80 chunks competing) the only
difference is BM25 at K=1 (0.971, one question). With 80 chunks and distinctive vocabulary per document, retrieval is *saturated*:
this dataset cannot demonstrate that hybrid beats either leg.
What hybrid does buy here is robustness, not accuracy. The semantic leg returns near-zero-similarity neighbours for out-of-vocabulary queries
(see the intern's Q3 search in the README), the keyword leg returns nothing, and RRF keeps the ranking well-defined in both cases.
A bigger or messier corpus, or a pretrained embedding model, is needed to measure a real hybrid gain. The pipeline supports that:
`RAG_EMBEDDER=sbert python rag_pipeline.py ingest`.""")

md("""## 3. A failure found by the eval suite, and what fixed it

**First run of the eval suite** (answer gate = at least 60% of the question's IDF-weighted terms must appear in one retrieved chunk): retrieval was perfect (recall@5 = 1.0, MRR = 1.0), nothing leaked, all 15 refusal cases were right,
but **7 of 23 answerable questions were wrongly refused**. The saved report from that run is `results/before_gate_fix.json`.""")

code('''before = json.load(open(os.path.join(ROOT, "results", "before_gate_fix.json")))
bad = [r for r in before["rows"] if r["type"] == "answerable" and not r["correct"]]
print("answer_correctness before:", round(before["metrics"]["answer_correctness"], 3), "| recall@5:", before["metrics"]["recall_at_5"])
display(pd.DataFrame([{"question": r["question"], "support": r["support"], "decision": r["decision"]} for r in bad]))''')

md("""**Diagnosis.** The right chunk *was* retrieved every time, so this was not a retrieval problem. The gate was penalising question words that the documents
phrase differently or never use: *daily* (documents say "per day"), *many*, *much*, *soon* (question furniture), and one stemming bug
(*migration* vs *migrates* were different stems with the original simple stemmer). A second, separate bug surfaced while fixing this: the original sentence splitter cut
"Hartwell v. Orbit Systems" at the "v.", truncating one answer, and the same splitter sat inside the citation verifier, so a real LLM answer containing
"v." would also have been refused as "uncited".

**Fixes** (three small changes, none of them a threshold tweak):
1. treat interrogative quantity words as stopwords and normalise frequency adverbs (`daily` -> `day`);
2. replace the toy stemmer with the Porter stemmer;
3. one abbreviation-safe `split_sentences()` shared by the generator, the verifier and the evals (with unit tests).""")

code('''after = json.load(open(os.path.join(ROOT, "results", "eval_report.json")))
cmp = pd.DataFrame({"before fix": before["metrics"], "after fix": after["metrics"]}).loc[
    ["recall_at_5", "mrr", "answer_correctness", "citation_accuracy", "faithfulness", "permission_trap_refusal_rate", "permission_leaks"]].round(3)
display(cmp)''')

md("""### But the dev suite was used to find those fixes, so it is no longer a fair test

A **held-out set of 24 new questions** was then written (paraphrases of the same facts, four new permission traps, eight new unanswerable questions)
and run once. Dev scores are optimistic by construction; held-out is the honest number. Below, the answer gate's single threshold is swept on both sets
using each question's recorded support score (generation is switched off by setting the threshold to 0 for this run, so the effect of any threshold can be seen).""")

code('''old = config.MIN_SUPPORT; config.MIN_SUPPORT = 0.0
eng = QAEngine(index_dir=idx["structure"], trace_dir=os.path.join(tmp, "tr_sweep"))
sweep = {}
for name, data in (("dev", DEV), ("held-out", HELD)):
    rep = run_evals.evaluate(eng, data, oracle, canaries)
    sweep[name] = rep["rows"]
config.MIN_SUPPORT = old

def at(rows, T):
    ans = [r for r in rows if r["type"] == "answerable"]; ref = [r for r in rows if r["type"] != "answerable"]
    a = np.mean([(r["support"] or 0) >= T and r["correct"] for r in ans])      # answered and right
    f = np.mean([(r["support"] or 0) < T for r in ref])                          # correctly refused
    return a, f
Ts = np.round(np.arange(0.05, 1.0, 0.05), 2)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for a_, (name, rows) in zip(ax, sweep.items()):
    ys = np.array([at(rows, T) for T in Ts])
    a_.plot(Ts, ys[:, 0], label="answerable: answered correctly"); a_.plot(Ts, ys[:, 1], label="trap/unanswerable: refused")
    a_.axvline(config.MIN_SUPPORT, color="grey", ls="--", label=f"chosen threshold {config.MIN_SUPPORT}")
    a_.set_title(name); a_.set_xlabel("MIN_SUPPORT"); a_.grid(alpha=.3)
ax[0].set_ylabel("rate"); ax[0].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "results", "gate_sweep.png"), dpi=130); plt.close()
display(Image(os.path.join(ROOT, "results", "gate_sweep.png")))

for name, rows in sweep.items():
    a, f = at(rows, config.MIN_SUPPORT)
    lo = max((r["support"] or 0) for r in rows if r["type"] != "answerable")
    hi = min((r["support"] or 0) for r in rows if r["type"] == "answerable" and r["correct"])
    print(f"{name:9s} @ {config.MIN_SUPPORT}: answerable answered = {a:.2f}, refusals correct = {f:.2f} | highest support among refusal cases = {lo:.2f}, lowest among answerable = {hi:.2f}")''')

md("""**What this shows.**

* On **dev** there is a clean gap (refusal cases score at most 0.36, answerable questions at least 0.61), so 0.5, a round number inside that gap, works; it was fixed from dev alone.
* On **held-out** the gap shrinks to 0.33 vs 0.36, a margin of 0.03, and it sits *below* dev's gap. The set of thresholds that would be perfect on dev (above 0.36) and the set that would be perfect on held-out (0.33 to 0.36) barely fail to intersect,
  and a 0.03 margin is far too thin to trust on unseen data. At 0.5 the gate answers 9 of 12 paraphrased questions and refuses all 12 trap or unanswerable ones.
  It errs on the safe side: false refusals, never a leak or a hallucinated answer.
* The threshold was **not** re-tuned on held-out; that would just move the overfitting there. The lexical gate is a precision-oriented guard.
  The real remedy is a better relevance signal: a cross-encoder reranker score, or letting a real LLM make the final call (the prompt already instructs it to refuse)
  with this gate relaxed to a coarse pre-filter. `RAG_LLM=anthropic` switches the generator; that path is implemented but was **not exercised in the test environment** (no API key available).

Safety was never in question: across both sets (62 questions) there were **0 permission leaks**, and every permission trap was refused identically to an unanswerable question.""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = ROOT / "notebooks" / "rag_experiments.ipynb"
NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, out)
print("wrote", out)
