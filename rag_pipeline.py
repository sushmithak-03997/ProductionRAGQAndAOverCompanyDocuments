"""Ingestion + access-controlled hybrid retrieval.

    python rag_pipeline.py ingest                       # build the index from data/documents/
    python rag_pipeline.py search "meal limit" --role employee

Design notes
* Every chunk is stored with department / sensitivity / allowed_roles. In Chroma the roles are stored as
  one boolean flag per role (role_intern=True ...), because Chroma metadata cannot hold lists.
* The access filter is part of the retrieval query for BOTH legs of the hybrid search:
    - semantic: Chroma `where={"role_<role>": True}`
    - keyword : a BM25 index built only over the chunks that role may read (so IDF statistics also
                never include text the role cannot see)
* A document with no declared (or a malformed) access rule defaults to DEFAULT_ALLOWED_ROLES (admin only).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from collections import Counter
from functools import lru_cache
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml
from nltk.stem import PorterStemmer

import config
from docparse import SUPPORTED, chunk_blocks, parse_document
from embeddings import load_embedder, new_embedder

# --------------------------------------------------------------------------- text analysis
_PORTER = PorterStemmer()
STOP = set("""a an and are as at be but by for from has have how i if in into is it its of on or our so that the
their them then there these they this to us was we were what when where which who whom why will with would you your
do does did can could should may might about any all also been being than too very
many much often soon long quickly usually typically exactly""".split())

# Frequency adverbs are rewritten to the noun the documents actually use ("daily" -> "day").
NORMALIZE = {"daily": "day", "weekly": "week", "monthly": "month", "yearly": "year", "annually": "year",
             "annual": "year", "quarterly": "quarter"}


@lru_cache(maxsize=None)
def stem(t: str) -> str:
    """Porter stemmer (no data download needed) after normalising frequency adverbs."""
    return _PORTER.stem(NORMALIZE.get(t, t))


_ABBREV = re.compile(r"\b(v|vs|mr|mrs|ms|dr|inc|ltd|co|corp|e\.g|i\.e|etc|no|approx|st)\.$", re.I)


def split_sentences(text: str) -> list[str]:
    """Sentence splitter that does not break after abbreviations such as 'v.' or 'Inc.'."""
    parts = [p for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$\[\"'(])", text.strip()) if p]
    out: list[str] = []
    for p in parts:
        if out and _ABBREV.search(out[-1]):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


# --------------------------------------------------------------------------- BM25
class BM25Index:
    def __init__(self, token_lists: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in token_lists]
        self.dl = np.array([len(t) for t in token_lists], dtype=float)
        self.N = len(token_lists)
        self.avgdl = float(self.dl.mean()) if self.N else 0.0
        self.df: Counter = Counter()
        for c in self.tf:
            self.df.update(c.keys())

    def idf(self, term: str) -> float:
        """Unseen terms get the maximum IDF: they are the most informative and the least supported."""
        df = self.df.get(term, 0)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def scores(self, q_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.N)
        for t in set(q_tokens):
            if t not in self.df:
                continue
            idf = self.idf(t)
            for i, c in enumerate(self.tf):
                f = c.get(t, 0)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl))
        return s


def rrf(rankings: list[list[str]], k: int = config.RRF_K) -> dict[str, float]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


# --------------------------------------------------------------------------- access control
def resolve_access(entry: dict | None) -> dict:
    """Return validated access metadata. Missing / empty / malformed rules => most restrictive default."""
    entry = entry if isinstance(entry, dict) else {}
    roles = entry.get("allowed_roles")
    if isinstance(roles, str):
        roles = [roles]
    if not isinstance(roles, list):
        roles = []
    roles = [r for r in roles if isinstance(r, str) and r in config.ROLES]   # unknown role names are dropped
    return {
        "allowed_roles": roles or list(config.DEFAULT_ALLOWED_ROLES),
        "sensitivity": entry.get("sensitivity") or config.DEFAULT_SENSITIVITY,
        "department": entry.get("department") or config.DEFAULT_DEPARTMENT,
        "declared": bool(roles),
    }


def load_manifest(docs_dir: Path) -> dict:
    p = Path(docs_dir) / "_access.yaml"
    if not p.exists():
        return {}
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return {}                      # unreadable manifest => everything falls back to default-deny
    return data if isinstance(data, dict) else {}


# --------------------------------------------------------------------------- ingestion
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    department: str
    sensitivity: str
    allowed_roles: list
    heading_path: str
    text: str
    kind: str
    doc_type: str
    source_path: str
    chunk_index: int

    @property
    def index_text(self) -> str:
        """Text that is embedded and keyword-indexed: heading path + body."""
        return f"{self.heading_path}\n{self.text}" if self.heading_path else self.text


def load_chunks(docs_dir: Path, strategy: str | None = None, **chunk_kw) -> list[Chunk]:
    docs_dir = Path(docs_dir)
    manifest = load_manifest(docs_dir)
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.name.startswith(("_", ".")) or path.suffix.lower() not in SUPPORTED:
            continue
        rel = path.relative_to(docs_dir).as_posix()
        entry = manifest.get(rel) or manifest.get(path.name)
        acc = resolve_access(entry)
        doc_id = (entry or {}).get("doc_id") or path.stem
        title = (entry or {}).get("title") or path.stem.replace("_", " ").title()
        blocks = parse_document(path)
        for i, rc in enumerate(chunk_blocks(blocks, strategy or config.CHUNK_STRATEGY, **chunk_kw)):
            chunks.append(Chunk(f"{doc_id}:{i}", doc_id, title, acc["department"], acc["sensitivity"],
                                acc["allowed_roles"], rc.heading_path, rc.text, rc.kind,
                                path.suffix.lower().lstrip("."), rel, i))
    return chunks


def _chroma_meta(c: Chunk) -> dict:
    m = {"doc_id": c.doc_id, "department": c.department, "sensitivity": c.sensitivity,
         "heading_path": c.heading_path, "chunk_index": c.chunk_index, "kind": c.kind}
    for r in config.ROLES:
        m[f"role_{r}"] = r in c.allowed_roles
    return m


def ingest(docs_dir: Path | None = None, index_dir: Path | None = None, strategy: str | None = None,
           embedder_name: str | None = None, **chunk_kw) -> dict:
    import chromadb

    docs_dir, index_dir = Path(docs_dir or config.DOCS_DIR), Path(index_dir or config.INDEX_DIR)
    t0 = time.perf_counter()
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True)

    chunks = load_chunks(docs_dir, strategy, **chunk_kw)
    if not chunks:
        raise SystemExit(f"No supported documents found in {docs_dir}")
    emb = new_embedder(embedder_name).fit([c.index_text for c in chunks])
    vectors = emb.embed([c.index_text for c in chunks])
    emb.save(index_dir)

    client = chromadb.PersistentClient(path=str(index_dir / "chroma"))
    col = client.create_collection("chunks", metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 500):
        part = chunks[i:i + 500]
        col.add(ids=[c.chunk_id for c in part], embeddings=vectors[i:i + 500].tolist(),
                documents=[c.index_text for c in part], metadatas=[_chroma_meta(c) for c in part])

    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
    meta = {"embedder": emb.name, "strategy": strategy or config.CHUNK_STRATEGY, "n_chunks": len(chunks),
            "n_docs": len({c.doc_id for c in chunks}), "roles": config.ROLES}
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    meta["seconds"] = round(time.perf_counter() - t0, 2)
    meta["undeclared_docs_defaulted_to_restricted"] = sorted({c.doc_id for c in chunks if c.allowed_roles == config.DEFAULT_ALLOWED_ROLES})
    return meta


# --------------------------------------------------------------------------- retrieval
@dataclass
class Retrieval:
    hits: list[dict]
    filters: dict
    timings_ms: dict
    n_accessible_chunks: int


class Retriever:
    def __init__(self, index_dir: Path | None = None):
        import chromadb

        self.index_dir = Path(index_dir or config.INDEX_DIR)
        if not (self.index_dir / "chunks.jsonl").exists():
            raise FileNotFoundError(f"No index at {self.index_dir}. Run: python rag_pipeline.py ingest")
        self.meta = json.loads((self.index_dir / "meta.json").read_text())
        self.chunks: dict[str, Chunk] = {}
        with open(self.index_dir / "chunks.jsonl", encoding="utf-8") as f:
            for line in f:
                c = Chunk(**json.loads(line))
                self.chunks[c.chunk_id] = c
        self.embedder = load_embedder(self.index_dir, self.meta["embedder"])
        self.col = chromadb.PersistentClient(path=str(self.index_dir / "chroma")).get_collection("chunks")
        self._bm25: dict[str, tuple[BM25Index, list[str]]] = {}
        self._tokens = {cid: set(tokenize(c.index_text)) for cid, c in self.chunks.items()}

    # ---- per-role keyword index (ACL applied BEFORE scoring)
    def _role_bm25(self, role: str) -> tuple[BM25Index, list[str]]:
        if role not in self._bm25:
            ids = [cid for cid, c in self.chunks.items() if role in c.allowed_roles]
            self._bm25[role] = (BM25Index([tokenize(self.chunks[i].index_text) for i in ids]), ids)
        return self._bm25[role]

    def search(self, query: str, role: str, k: int = config.TOP_K, mode: str = "hybrid") -> Retrieval:
        """mode: hybrid | semantic | bm25. Unknown roles see nothing."""
        timings = {}
        filters = {"role": role, "chroma_where": {f"role_{role}": True}, "bm25_scope": f"chunks readable by '{role}'"}
        t = time.perf_counter()
        if role not in config.ROLES:
            return Retrieval([], filters, {"filter": 0.0}, 0)
        bm25, ids = self._role_bm25(role)
        timings["filter"] = (time.perf_counter() - t) * 1000
        n_acc = len(ids)
        if n_acc == 0:
            return Retrieval([], filters, timings, 0)

        sem_scores, sem_rank, bm_scores, bm_rank = {}, [], {}, []
        use_sem = mode in ("hybrid", "semantic") and config.USE_SEMANTIC
        use_bm = mode in ("hybrid", "bm25") and config.USE_BM25

        if use_sem:
            t = time.perf_counter()
            qv = self.embedder.embed([query])[0]
            if float(np.linalg.norm(qv)) > 0:       # an all-zero vector means no known vocabulary
                res = self.col.query(query_embeddings=[qv.tolist()], n_results=min(config.CANDIDATES, n_acc),
                                     where={f"role_{role}": True})
                for cid, dist in zip(res["ids"][0], res["distances"][0]):
                    sem_scores[cid] = 1.0 - dist
                    sem_rank.append(cid)
            timings["semantic"] = (time.perf_counter() - t) * 1000

        if use_bm:
            t = time.perf_counter()
            s = bm25.scores(tokenize(query))
            order = np.argsort(-s)[: config.CANDIDATES]
            for i in order:
                if s[i] > 0:
                    bm_scores[ids[i]] = float(s[i])
                    bm_rank.append(ids[i])
            timings["bm25"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        if mode == "hybrid":
            fused = rrf([r for r in (sem_rank, bm_rank) if r])
        else:
            fused = {cid: 1.0 / (config.RRF_K + r) for r, cid in enumerate(sem_rank or bm_rank, 1)}
        top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        timings["fuse"] = (time.perf_counter() - t) * 1000
        hits = [{"chunk_id": cid, "doc_id": self.chunks[cid].doc_id, "semantic": sem_scores.get(cid),
                 "bm25": bm_scores.get(cid), "rrf": round(score, 6),
                 "semantic_rank": sem_rank.index(cid) + 1 if cid in sem_rank else None,
                 "bm25_rank": bm_rank.index(cid) + 1 if cid in bm_rank else None} for cid, score in top]
        return Retrieval(hits, filters, timings, n_acc)

    def support(self, query: str, role: str, chunk_ids: list[str]) -> float:
        """IDF-weighted share of the question's terms found in the single best retrieved chunk.

        IDF is computed over the role's accessible chunks only. A term the role cannot see anywhere
        (e.g. 'revenue' for an intern) is unseen => maximal IDF => support collapses => refusal.
        """
        if role not in config.ROLES or not chunk_ids:
            return 0.0
        bm25, _ = self._role_bm25(role)
        q = sorted(set(tokenize(query)))
        if not q:
            return 0.0
        total = sum(bm25.idf(t) for t in q)
        best = max(sum(bm25.idf(t) for t in q if t in self._tokens[cid]) for cid in chunk_ids)
        return best / total if total else 0.0


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="parse, chunk, embed and index a folder of documents")
    p.add_argument("--docs", default=str(config.DOCS_DIR))
    p.add_argument("--index", default=str(config.INDEX_DIR))
    p.add_argument("--strategy", default=config.CHUNK_STRATEGY, choices=["structure", "fixed"])
    s = sub.add_parser("search", help="debug retrieval")
    s.add_argument("query")
    s.add_argument("--role", default="employee", choices=config.ROLES)
    s.add_argument("--mode", default="hybrid", choices=["hybrid", "semantic", "bm25"])
    s.add_argument("-k", type=int, default=config.TOP_K)
    a = ap.parse_args()
    if a.cmd == "ingest":
        print(json.dumps(ingest(a.docs, a.index, a.strategy), indent=2))
    else:
        r = Retriever()
        res = r.search(a.query, a.role, a.k, a.mode)
        print(f"role={a.role} accessible_chunks={res.n_accessible_chunks} filters={res.filters['chroma_where']}")
        for h in res.hits:
            c = r.chunks[h["chunk_id"]]
            print(f"{h['chunk_id']:<42} rrf={h['rrf']:.4f} sem={h['semantic']} bm25={h['bm25']}\n   [{c.heading_path}] {c.text[:100]!r}")


if __name__ == "__main__":
    main()
