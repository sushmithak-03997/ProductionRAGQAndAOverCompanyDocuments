import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from rag_pipeline import ingest  # noqa: E402


@pytest.fixture(scope="session")
def index_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("index")
    ingest(config.DOCS_DIR, d)
    return d


@pytest.fixture(scope="session")
def retriever(index_dir):
    from rag_pipeline import Retriever
    return Retriever(index_dir)


@pytest.fixture()
def engine(index_dir, tmp_path):
    from qa_engine import QAEngine
    return QAEngine(index_dir=index_dir, trace_dir=tmp_path / "traces")
