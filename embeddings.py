"""Pluggable embedders.

lsa    TF-IDF + truncated SVD, fitted on the corpus. Fully offline and deterministic, which is what lets
       the eval suite run in CI with no API keys or model downloads. It captures word co-occurrence
       ("latent semantics"), but it is weaker than a pretrained model.
sbert  sentence-transformers (default all-MiniLM-L6-v2). Set RAG_EMBEDDER=sbert.
openai text-embedding-3-small. Set RAG_EMBEDDER=openai and OPENAI_API_KEY.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

import config


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, n, out=np.zeros_like(m), where=n > 0)


class LSAEmbedder:
    name = "lsa"

    def __init__(self):
        self.vec = None
        self.svd = None

    def fit(self, texts: list[str]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        x = self.vec.fit_transform(texts)
        dim = max(2, min(128, x.shape[0] - 1, x.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=dim, random_state=0)
        self.svd.fit(x)
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.svd.transform(self.vec.transform(texts)).astype("float32"))

    def save(self, d: Path):
        with open(d / "embedder_lsa.pkl", "wb") as f:     # trusted file written by our own ingest step
            pickle.dump((self.vec, self.svd), f)

    @classmethod
    def load(cls, d: Path):
        e = cls()
        with open(d / "embedder_lsa.pkl", "rb") as f:
            e.vec, e.svd = pickle.load(f)
        return e


class SBertEmbedder:
    name = "sbert"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(config.SBERT_MODEL)

    def fit(self, texts):
        return self

    def embed(self, texts):
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype="float32")

    def save(self, d):
        pass

    @classmethod
    def load(cls, d):
        return cls()


class OpenAIEmbedder:
    name = "openai"

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI()

    def fit(self, texts):
        return self

    def embed(self, texts):
        out = []
        for i in range(0, len(texts), 96):
            r = self.client.embeddings.create(model=config.OPENAI_EMBED_MODEL, input=texts[i:i + 96])
            out += [d.embedding for d in r.data]
        return _normalize(np.asarray(out, dtype="float32"))

    def save(self, d):
        pass

    @classmethod
    def load(cls, d):
        return cls()


EMBEDDERS = {"lsa": LSAEmbedder, "sbert": SBertEmbedder, "openai": OpenAIEmbedder}


def new_embedder(name: str | None = None):
    return EMBEDDERS[name or config.EMBEDDER]()


def load_embedder(index_dir: Path, name: str):
    return EMBEDDERS[name].load(index_dir)
