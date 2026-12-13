"""Every third-party module imported by the project must be declared in the requirements files."""
import ast
import sys
from pathlib import Path

import config

# import name -> distribution name
DIST = {"yaml": "pyyaml", "docx": "python-docx", "sklearn": "scikit-learn", "pymupdf": "pymupdf", "fitz": "pymupdf",
        "nltk": "nltk", "numpy": "numpy", "chromadb": "chromadb", "reportlab": "reportlab", "matplotlib": "matplotlib",
        "pandas": "pandas", "nbformat": "nbformat", "nbclient": "nbclient", "pytest": "pytest", "IPython": "ipykernel"}
OPTIONAL = {"sentence_transformers", "anthropic", "openai"}


def _declared(path):
    names = set()
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            names.add(line.split(">")[0].split("=")[0].split("<")[0].split("[")[0].strip().lower())
    return names


def test_all_imports_are_declared():
    declared = _declared(config.ROOT / "requirements.txt")
    stdlib = set(sys.stdlib_module_names)
    local = {p.stem for p in config.ROOT.rglob("*.py")}
    missing = set()
    for path in config.ROOT.rglob("*.py"):
        if ".venv" in path.parts or "index" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]
            for m in mods:
                if m in stdlib or m in local or m in OPTIONAL or m == "__future__":
                    continue
                if DIST.get(m, m).lower() not in declared:
                    missing.add((m, path.name))
    assert not missing, f"imported but not in requirements.txt: {sorted(missing)}"
    assert _declared(config.ROOT / "requirements-optional.txt") >= {"sentence-transformers", "anthropic", "openai"}
