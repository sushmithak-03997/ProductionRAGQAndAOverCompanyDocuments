"""Central configuration. Every knob can be overridden with an environment variable."""
import os
import warnings
from pathlib import Path

# Silence a known third-party DeprecationWarning (SWIG-generated types in a dependency) and ChromaDB telemetry.
warnings.filterwarnings("ignore", message=r"builtin type .* has no __module__ attribute", category=DeprecationWarning)
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

ROOT = Path(__file__).resolve().parent
DOCS_DIR = Path(os.getenv("RAG_DOCS_DIR", ROOT / "data" / "documents"))
INDEX_DIR = Path(os.getenv("RAG_INDEX_DIR", ROOT / "index"))
TRACE_DIR = Path(os.getenv("RAG_TRACE_DIR", ROOT / "traces"))

# Roles, least to most privileged (privilege is NOT implied by order: access is explicit per document).
ROLES = ["intern", "employee", "manager", "finance", "legal", "executive", "admin"]
# A document with no (or malformed) access rules resolves to this. Never public.
DEFAULT_ALLOWED_ROLES = ["admin"]
DEFAULT_SENSITIVITY = "restricted"
DEFAULT_DEPARTMENT = "unclassified"

# Chunking
CHUNK_STRATEGY = os.getenv("RAG_CHUNK_STRATEGY", "structure")  # structure | fixed
MAX_CHUNK_CHARS = int(os.getenv("RAG_MAX_CHUNK_CHARS", "900"))
MAX_TABLE_CHARS = 1500
FIXED_CHUNK_CHARS = int(os.getenv("RAG_FIXED_CHUNK_CHARS", "500"))
FIXED_OVERLAP = 50

# Embeddings: lsa (offline, no downloads) | sbert (sentence-transformers) | openai
EMBEDDER = os.getenv("RAG_EMBEDDER", "lsa")
SBERT_MODEL = os.getenv("RAG_SBERT_MODEL", "all-MiniLM-L6-v2")
OPENAI_EMBED_MODEL = os.getenv("RAG_OPENAI_EMBED_MODEL", "text-embedding-3-small")

# Retrieval
TOP_K = int(os.getenv("RAG_TOP_K", "5"))
CANDIDATES = int(os.getenv("RAG_CANDIDATES", "20"))
RRF_K = 60
USE_SEMANTIC = os.getenv("RAG_USE_SEMANTIC", "1") == "1"
USE_BM25 = os.getenv("RAG_USE_BM25", "1") == "1"

# Answering
# Minimum IDF-weighted share of the question's terms that one retrieved chunk must contain.
MIN_SUPPORT = float(os.getenv("RAG_MIN_SUPPORT", "0.95"))
LLM_PROVIDER = os.getenv("RAG_LLM", "extractive")  # extractive | anthropic | openai
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "")
REFUSAL = "I don't have enough information to answer that."
