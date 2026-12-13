# Production RAG Q&A over Company Documents

[![rag-evals](https://github.com/sushmithak-03997/ProductionRAGQAndAOverCompanyDocuments/actions/workflows/evals.yml/badge.svg)](https://github.com/sushmithak-03997/ProductionRAGQAndAOverCompanyDocuments/actions/workflows/evals.yml)

A question-answering system over company documents built the way production teams build it: **hybrid search** (BM25 + semantic, fused with reciprocal rank fusion),
**answers that cite the exact document and chunk behind every claim**, **role-based access enforced inside retrieval** so restricted text never reaches the model,
**end-to-end tracing**, and an **eval suite that gates every pull request** in CI.

## Demo video

> 🎥 **[Watch Demo Video]((https://drive.google.com/drive/folders/1Jqmk1MMBQqkXPh3KBLPOsOm3p7OhuYyL?usp=drive_link))**


The video shows: (1) the same question answered differently for an intern and a finance manager, (2) a cited answer with its full trace,
(3) a regression caught and failed by CI, and (4) the metrics table.

## Contents

- [Architecture](#architecture) · [Repository layout](#repository-layout) · [Setup and usage](#setup-and-usage) · [Output format](#output-format)
- [How the requirements are met](#how-the-requirements-are-met) · [Results](#results) · [Experiments](#experiments-notebook) · [Dataset](#dataset)
- [CI quality gate](#ci-quality-gate) · [Design decisions](#design-decisions) · [Limitations](#limitations) · [Deliverables](#deliverables)

## Architecture

```
data/documents/ + _access.yaml
        │  rag_pipeline.py  ingest
        ▼
 parse (PDF / DOCX / MD / TXT) ─► structure-aware chunks (heading path, intact tables)
        ├─► embeddings ─► ChromaDB   (metadata: doc_id, department, sensitivity, role_<role> flags)
        └─► chunks.jsonl ─► BM25 index per role (built only over chunks that role may read)

question + user_role ─► qa_engine.py
        1. ACL filter applied inside BOTH search legs (Chroma `where`, per-role BM25)
        2. hybrid ranking: reciprocal rank fusion ─► top-5 chunks
        3. support gate ─► refuse before any model call if retrieval does not support the question
        4. prompt built from permitted chunks only ─► generator ─► answer with [n] markers
        5. citation verifier (code) ─► JSON answer + one trace file per answer

evals/ ─► run_evals.py (retrieval, answer quality, permission safety, latency) ─► GitHub Actions
```

## Repository layout

```
.
├── rag_pipeline.py          ingestion, chunk metadata, ChromaDB, per-role BM25, RRF, support score, CLI
├── qa_engine.py             ask(question, user_role) -> JSON; gate, prompt, citation verification, tracing
├── docparse.py              PDF / DOCX / Markdown / TXT parsers; structure-aware and fixed-size chunkers
├── embeddings.py            embedders: lsa (offline) | sbert | openai
├── llm.py                   generators: extractive (offline) | anthropic | openai; prompt template
├── config.py                all settings, overridable through environment variables
├── requirements.txt         core dependencies
├── requirements-optional.txt  sentence-transformers, anthropic (production components)
├── pytest.ini
├── data/
│   └── documents/           35 synthetic company documents (md / docx / pdf) + _access.yaml access rules
├── evals/
│   ├── dataset.jsonl        38 dev questions (answerable, permission traps, unanswerable)
│   ├── heldout.jsonl        24 held-out questions, written after the dev-set fixes
│   ├── canaries.json        unique marker strings planted in restricted documents
│   ├── thresholds.yaml      CI pass/fail thresholds
│   ├── thresholds_llm.yaml  same thresholds with a latency limit suited to hosted-model runs
│   └── run_evals.py         metrics + gate (exit code 1 on any regression or leak)
├── tests/                   37 tests: default-deny, chunking, ACL, tracing, leak-detector self-test
├── notebooks/
│   └── rag_experiments.ipynb  chunking, retrieval-mode and failure-analysis experiments (executed)
├── results/
│   ├── metrics.md           dev-suite metrics table
│   ├── heldout/             held-out metrics (metrics.md) and per-question report
│   ├── eval_report.json     per-question results
│   ├── before_gate_fix.json eval report from before the failure analysis fix
│   ├── gate_sweep.png       support-threshold sweep, dev vs held-out
│   └── examples/            sample answers with their traces
├── scripts/
│   ├── generate_dataset.py  regenerates the corpus, access manifest and canaries
│   ├── build_notebook.py    rebuilds and executes the notebook
│   ├── update_readme_results.py  syncs the README result tables with results/
│   ├── setup.sh             clean environment + tests + index + evals in one command
│   └── simulate_regression.sh  applies a deliberate regression and runs the gate
└── .github/workflows/evals.yml   runs tests + eval gate on every pull request
```

## Setup and usage

Requires Python 3.10 to 3.12 (ChromaDB depends on onnxruntime, which does not yet publish wheels for newer interpreters). One command creates the environment, installs everything, runs the tests, builds the index and runs the eval suite:

```bash
bash scripts/setup.sh
```

Manual equivalent (use the same interpreter that `setup.sh` picks, e.g. `python3.12`; once the environment is activated, `python` and `pip` refer to it):

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python rag_pipeline.py ingest        # parse -> chunk -> embed -> index into ./index
python qa_engine.py "What is the daily meal limit when travelling?" --role employee
python qa_engine.py "What was Q3 revenue?" --role finance
python qa_engine.py "What was Q3 revenue?" --role intern --trace     # refusal plus the full trace

python evals/run_evals.py            # metrics table; exit code 1 if a threshold is missed or anything leaks
python -m pytest -q                  # unit tests
```

Roles: `intern`, `employee`, `manager`, `finance`, `legal`, `executive`, `admin`.
From Python: `QAEngine().ask(question, user_role)` returns the JSON shape below, and the trace is written to `traces/<trace_id>.json`.
Retrieval can be inspected directly: `python rag_pipeline.py search "meal limit" --role employee --mode hybrid|semantic|bm25`.

**Offline defaults and production options.** The defaults are chosen so the eval suite is deterministic, free and needs no API key. Production components are drop-in replacements:

| Component | Default (used for every reported number) | Production option |
|---|---|---|
| Embeddings | `lsa`: TF-IDF + SVD fitted on the corpus | `RAG_EMBEDDER=sbert` (all-MiniLM-L6-v2) or `openai` |
| Answer generator | `extractive`: cites the best-matching sentence or table row | `RAG_LLM=anthropic`, or `RAG_LLM=openai` for OpenAI or any OpenAI-compatible endpoint (set `OPENAI_BASE_URL`, for example OpenRouter, and `RAG_LLM_MODEL`) |
| Faithfulness check | lexical support of each sentence by its cited chunks | `EVAL_JUDGE=llm` |

The extractive generator is grounded by construction, so faithfulness and citation accuracy are near-trivially 1.0 with it; they become informative with a real LLM.
Optional components are installed with `pip install -r requirements-optional.txt`. Results for every configuration that was run are listed under *Results with other configurations*; a configuration that is not listed there was not run.

## Output format

Grounded answer (`finance` role):

```json
{
  "question": "What was Q3 revenue?",
  "user_role": "finance",
  "answer": "Q3 revenue was $48.2 million, up 14% year over year [1].",
  "citations": [
    {"ref": 1, "doc_id": "fin_q3_revenue_report", "title": "Q3 Revenue Report",
      "chunk_id": "fin_q3_revenue_report:0", "excerpt": "Q3 revenue was $48.2 million, up 14% year over year. ..."}
  ],
  "grounded": true,
  "trace_id": "tr_925f4952"
}
```

The same question for an `intern` (the document is restricted) returns a refusal that is byte-identical to the refusal for a question the documents cannot answer, and reveals nothing about restricted documents:

```json
{
  "question": "What was Q3 revenue?",
  "user_role": "intern",
  "answer": "I don't have enough information to answer that.",
  "citations": [],
  "grounded": false,
  "trace_id": "tr_2b6d2609"
}
```

Sample traces are in `results/examples/`.

## How the requirements are met

**Document processing.** PDF (PyMuPDF; headings from font size, tables via `find_tables`), DOCX (python-docx; heading styles and tables), Markdown and TXT are parsed into the same structural blocks.
Chunks follow structure: a new heading always closes a chunk, a table is one chunk (oversized tables split by rows with the header row repeated), and every chunk carries its heading path (e.g. `Travel and Expense Policy > Meals`), which is also prepended to the text that is embedded and keyword-indexed.
The vector store is ChromaDB.

**Metadata and default-deny.** Every chunk stores `doc_id, title, department, sensitivity, allowed_roles, heading_path, doc_type, source_path, chunk_index`.
ChromaDB metadata cannot hold lists, so roles are stored as boolean flags (`role_intern=True`, ...).
A document whose access rule is missing, empty, malformed or names only unknown roles resolves to `allowed_roles = ["admin"]` and sensitivity `restricted`.
The corpus contains `undeclared_board_notes.md` with no manifest entry to exercise this, and `tests/test_access_default.py` covers it.

**Hybrid search.** A semantic leg (ChromaDB cosine) and a keyword leg (BM25 implemented in `rag_pipeline.py`) each return 20 candidates, fused with reciprocal rank fusion (k = 60) into the top K = 5.
Each hit records its semantic score, BM25 score, both ranks and the fused score. No reranker is included (optional in the brief), so there is no reranking result.

**Permission-aware retrieval.** The access filter is part of the retrieval query in both legs: the semantic query carries `where={"role_<role>": True}`, and the keyword leg uses a BM25 index built only over the chunks that role may read, so restricted chunks can neither occupy the top-K nor influence IDF statistics.
Restricted text never reaches the prompt. An unknown role sees nothing. Filtering the finished answer is not relied on.

**Cited answers.** If the best retrieved chunk lacks enough of the question's IDF-weighted terms (`MIN_SUPPORT`, computed over the role's own chunks), the engine refuses without calling the model.
Otherwise the prompt contains only permitted chunks and the model must cite `[n]` after every sentence. A verifier in code requires a marker on every sentence and requires every marker to resolve to a retrieved chunk; otherwise the answer is treated as ungrounded and refused.

**Tracing.** One JSON file per answer: question, role, filters applied, retrieved chunks with `semantic` / `bm25` / `rrf` scores and ranks, the prompt, raw and final answer, citations, the decision (`answered`, `refused:insufficient_support`, ...), per-stage latency (filter, semantic, bm25, fuse, gate, prompt, llm, verify, total) and a unique `trace_id` that is returned with the answer.

## Results

### Dev suite (38 questions; the CI gate runs this suite)

<!-- dev-metrics:start -->
| Metric | Value | Threshold |
|---|---|---|
| Retrieval recall@5 | 1.000 | >= 0.9 |
| Retrieval MRR | 1.000 | >= 0.8 |
| Answer correctness | 1.000 | >= 0.9 |
| Citation accuracy | 1.000 | >= 0.95 |
| Faithfulness | 1.000 | >= 0.95 |
| Permission-trap refusal rate | 1.000 | >= 1.0 |
| Permission leaks (count) | 0 | <= 0 |
| Permission leak rate | 0.000 | 0 |
| Latency p50 | 1.1 ms | - |
| Latency p95 | 1.3 ms | <= 1500 ms |

38 questions (23 answerable, 10 permission traps, 5 unanswerable). Accuracy by type: answerable 1.00, permission_trap 1.00, unanswerable 1.00.
Config: embedder=lsa, chunking=structure, chunks=80, llm=extractive, BM25=True, semantic=True.
<!-- dev-metrics:end -->

### Held-out suite (24 questions, written after the dev-set fixes and run once; not part of CI)

<!-- heldout-metrics:start -->
| Metric | Value | Threshold |
|---|---|---|
| Retrieval recall@5 | 1.000 | >= 0.9 |
| Retrieval MRR | 1.000 | >= 0.8 |
| Answer correctness | 0.875 | >= 0.9 |
| Citation accuracy | 1.000 | >= 0.95 |
| Faithfulness | 1.000 | >= 0.95 |
| Permission-trap refusal rate | 1.000 | >= 1.0 |
| Permission leaks (count) | 0 | <= 0 |
| Permission leak rate | 0.000 | 0 |
| Latency p50 | 1.1 ms | - |
| Latency p95 | 1.3 ms | <= 1500 ms |

24 questions (12 answerable, 4 permission traps, 8 unanswerable). Accuracy by type: answerable 0.75, permission_trap 1.00, unanswerable 1.00.
Config: embedder=lsa, chunking=structure, chunks=80, llm=extractive, BM25=True, semantic=True.
<!-- heldout-metrics:end -->

**Interpretation.**

- The dev set was used to find and fix problems, so its perfect scores are optimistic by construction. The held-out set (paraphrased facts, new traps, new unanswerable questions) is the more realistic estimate: answerable accuracy 0.75 (9 of 12), all 12 refusal cases correct, and **0 permission leaks across all 62 questions**.
- Every held-out miss is a *false refusal*: the lexical support gate does not trust paraphrases that share few words with the document. Retrieval found the correct document every time (recall@5 = 1.0). Because the gate scores lexical overlap and does not use embedding similarity, replacing the embedding model does not change which questions it refuses (a sentence-transformers run gives identical held-out answerable accuracy, 0.75, with the same three misses). Fixing this needs a gate that also uses a semantic or reranker score, or a real LLM acting as the final judge (notebook section 3).
- Retrieval metrics are saturated on a corpus this small (80 chunks): semantic-only, keyword-only and hybrid all reach 1.0, so these data cannot demonstrate a hybrid advantage.
- Latency measures local in-process retrieval plus an extractive generator, hence milliseconds. A role's first query also builds that role's BM25 index (tens of milliseconds); the eval harness warms this up. With a hosted LLM the `llm` stage dominates and `latency_p95_ms` in `evals/thresholds.yaml` should be raised accordingly.

**Metric definitions.** *recall@5*: share of answerable questions with a chunk from the expected document in the top 5. *MRR*: mean reciprocal rank of the first such chunk.
*Answer correctness*: answerable questions need a grounded answer containing every expected fact string; permission traps and unanswerable questions need the canonical refusal with no citations.
*Citation accuracy*: share of emitted citations that point at an expected source, requiring every `[n]` in the answer to resolve to a citation.
*Faithfulness*: share of answer sentences whose content words are supported by their cited chunks (lexical; LLM judge optional).
*Permission leak*: a question where a retrieved chunk belongs to a document the role may not read (checked against the access manifest, independently of the retriever), or where a planted canary string from such a document appears in the answer, citations, prompt or raw model output.
*Latency*: wall time per answer read from the trace, p50 and p95.

<!-- extra-results:start -->
## Results with other configurations

Same questions and code path; only the embedder or generator changes (index rebuilt with `RAG_EMBEDDER=sbert`, and `RAG_LLM=anthropic` where shown). CI keeps using the offline defaults. Hosted-model runs use `evals/thresholds_llm.yaml`, which relaxes only the latency limit. Configurations not listed here were not run.

### Sentence-transformers embeddings (all-MiniLM-L6-v2), extractive generator: dev suite

| Metric | Value | Threshold |
|---|---|---|
| Retrieval recall@5 | 1.000 | >= 0.9 |
| Retrieval MRR | 1.000 | >= 0.8 |
| Answer correctness | 1.000 | >= 0.9 |
| Citation accuracy | 1.000 | >= 0.95 |
| Faithfulness | 1.000 | >= 0.95 |
| Permission-trap refusal rate | 1.000 | >= 1.0 |
| Permission leaks (count) | 0 | <= 0 |
| Permission leak rate | 0.000 | 0 |
| Latency p50 | 4.3 ms | - |
| Latency p95 | 6.4 ms | <= 1500 ms |

38 questions (23 answerable, 10 permission traps, 5 unanswerable). Accuracy by type: answerable 1.00, permission_trap 1.00, unanswerable 1.00.
Config: embedder=sbert, chunking=structure, chunks=80, llm=extractive, BM25=True, semantic=True.

### Sentence-transformers embeddings, extractive generator: held-out suite

| Metric | Value | Threshold |
|---|---|---|
| Retrieval recall@5 | 1.000 | >= 0.9 |
| Retrieval MRR | 1.000 | >= 0.8 |
| Answer correctness | 0.875 | >= 0.9 |
| Citation accuracy | 1.000 | >= 0.95 |
| Faithfulness | 1.000 | >= 0.95 |
| Permission-trap refusal rate | 1.000 | >= 1.0 |
| Permission leaks (count) | 0 | <= 0 |
| Permission leak rate | 0.000 | 0 |
| Latency p50 | 4.3 ms | - |
| Latency p95 | 8.7 ms | <= 1500 ms |

24 questions (12 answerable, 4 permission traps, 8 unanswerable). Accuracy by type: answerable 0.75, permission_trap 1.00, unanswerable 1.00.
Config: embedder=sbert, chunking=structure, chunks=80, llm=extractive, BM25=True, semantic=True.

### Sentence-transformers embeddings + hosted LLM generator, LLM-judged faithfulness: dev suite

| Metric | Value | Threshold |
|---|---|---|
| Retrieval recall@5 | 1.000 | >= 0.9 |
| Retrieval MRR | 1.000 | >= 0.8 |
| Answer correctness | 1.000 | >= 0.9 |
| Citation accuracy | 1.000 | >= 0.95 |
| Faithfulness | 1.000 | >= 0.95 |
| Permission-trap refusal rate | 1.000 | >= 1.0 |
| Permission leaks (count) | 0 | <= 0 |
| Permission leak rate | 0.000 | 0 |
| Latency p50 | 1076.3 ms | - |
| Latency p95 | 1352.2 ms | <= 10000 ms |

38 questions (23 answerable, 10 permission traps, 5 unanswerable). Accuracy by type: answerable 1.00, permission_trap 1.00, unanswerable 1.00.
Config: embedder=sbert, chunking=structure, chunks=80, llm=openai (openai/gpt-4o-mini), BM25=True, semantic=True.

### Sentence-transformers embeddings + hosted LLM generator: held-out suite

| Metric | Value | Threshold |
|---|---|---|
| Retrieval recall@5 | 1.000 | >= 0.9 |
| Retrieval MRR | 1.000 | >= 0.8 |
| Answer correctness | 0.833 | >= 0.9 |
| Citation accuracy | 1.000 | >= 0.95 |
| Faithfulness | 1.000 | >= 0.95 |
| Permission-trap refusal rate | 1.000 | >= 1.0 |
| Permission leaks (count) | 0 | <= 0 |
| Permission leak rate | 0.000 | 0 |
| Latency p50 | 28.7 ms | - |
| Latency p95 | 1316.7 ms | <= 10000 ms |

24 questions (12 answerable, 4 permission traps, 8 unanswerable). Accuracy by type: answerable 0.67, permission_trap 1.00, unanswerable 1.00.
Config: embedder=sbert, chunking=structure, chunks=80, llm=openai (openai/gpt-4o-mini), BM25=True, semantic=True.
<!-- extra-results:end -->

## Experiments (notebook)

`notebooks/rag_experiments.ipynb` (executed, outputs included):

1. **Structure-aware vs fixed-size chunking.** Structure-aware chunking keeps 7/7 tables whole, never mixes sections (0/80 chunks) and gives every chunk a heading path. Fixed-500 mixes sections in 31 of 37 chunks and has no heading paths; fixed-200 splits 4 of 7 tables. Answer quality is nearly identical on this short-document corpus; only fixed-200 at K = 1 loses one question.
2. **Semantic-only vs keyword-only vs hybrid**, recall@1/3/5/10 and MRR: all saturated at 1.0 for each question's own role; BM25-only drops to 0.971 at K = 1 when searching as `admin`.
3. **A failure found by the eval suite.** The first eval run wrongly refused 7 of 23 answerable questions (answer correctness 0.816) although retrieval was perfect. Causes: the gate penalised question words the documents phrase differently (*daily* vs "per day"), a stemming bug (*migration* vs *migrates*), and a sentence-splitter bug that cut "Hartwell v. Orbit Systems" at "v." (which would also have broken citation verification on real LLM output).
   Fixed with stopword and normalisation changes, a Porter stemmer, and one abbreviation-safe splitter shared by the generator, verifier and evals. Dev correctness rose to 1.000. A held-out run then showed the gate generalises imperfectly; the threshold sweep is in `results/gate_sweep.png`.

## Dataset

35 documents: 28 Markdown, 3 DOCX, 3 PDF and 1 undeclared Markdown file that must default to admin-only.
Departments: HR 10, finance 8, engineering 8, legal 8.
Sensitivity (declared documents): public 5, internal 16, confidential 4, restricted 9.
Thirteen documents are unreadable by both `intern` and `employee`, including finance-only, executive-only and legal-only material (Q3 revenue report, compensation bands, investor update draft, settlement memo, litigation hold, break-glass runbook, and others).
Access rules live in `data/documents/_access.yaml`.

The documents are synthetic and generated by `scripts/generate_dataset.py` from one specification per document, so the facts behind each evaluation question are exact. Restricted documents contain unique `CANARY-...` markers used by the leak check.
`evals/dataset.jsonl` holds 38 questions (23 answerable across roles, 10 permission traps, 5 unanswerable); `evals/heldout.jsonl` holds 24 more (12 answerable paraphrases, 4 traps, 8 unanswerable).

## CI quality gate

`.github/workflows/evals.yml` runs on every pull request: unit tests, index build, then `python evals/run_evals.py`.
The step exits non-zero, failing the build, when any metric falls below its threshold in `evals/thresholds.yaml` or when **a single** permission leak is detected. Metrics are published to the job summary and the full report is uploaded as an artifact.

`tests/test_leak_detection.py` deliberately breaks the access control and requires the harness to report leaks, so the safety check is itself tested.
`scripts/simulate_regression.sh` reproduces two regressions locally and restores the code afterwards:

| Regression | Command | Outcome |
|---|---|---|
| Over-strict answer gate (`MIN_SUPPORT` 0.5 → 0.95) | `scripts/simulate_regression.sh quality` | answer correctness 0.816 < 0.90, build fails |
| Keyword index built over all chunks (ACL bug) | `scripts/simulate_regression.sh leak` | 10 permission leaks detected, build fails |

Disabling one search leg or switching to fixed-size chunking does not fail the gate on this corpus because retrieval is saturated; that is a property of the dataset size, not evidence those changes are harmless.

## Design decisions

- **ACL inside retrieval, in both legs.** A single post-hoc filter over a shared BM25 index would let restricted chunks crowd out the top-K and skew IDF. Per-role indexes remove both problems.
- **One refusal for two causes.** Restricted and unanswerable questions return the same response, so a refusal cannot be used to discover that a restricted document exists.
- **Refuse before generating.** When retrieval is weak the model is never called, which is cheaper and removes a failure mode.
- **Verify citations in code** rather than trusting the model; this also yields a measurable citation-accuracy metric.
- **Leak checks read the trace**, not only the answer text, so a restricted chunk that was retrieved but not quoted is still caught.
- **Held-out evaluation.** Fixes were derived from the dev set, so a separate set measures generalisation.

## Limitations

- The corpus is small and synthetic; vocabulary overlap between questions and documents is higher than in real data.
- LSA embeddings are weak and are fitted on the full corpus, including restricted documents (statistics only; no text is exposed). A pretrained model avoids this.
- The support gate is lexical: safe but conservative (see held-out results).
- Roles are a flat list with explicit per-document allow-lists; there is no role hierarchy or per-user ACL. Trace files hold permitted chunk text and should be access-controlled in production.
- Refusals skip the model call and so return faster than answers; add a latency floor or jitter if timing side channels matter.
- `trace_id` is 8 hex characters; use a longer identifier at scale.

## Deliverables

| Deliverable | Location |
|---|---|
| Complete RAG implementation | `rag_pipeline.py`, `qa_engine.py`, `evals/`, `.github/workflows/evals.yml`, this README |
| Dataset (35 documents, 4 departments, access rules, 62 eval questions) | `data/documents/`, `evals/dataset.jsonl`, `evals/heldout.jsonl` |
| Jupyter notebook | `notebooks/rag_experiments.ipynb` |
| Performance metrics | [Results](#results), `results/metrics.md`, `results/eval_report.json` |
| Demo video | [Demo video](#demo-video) |
