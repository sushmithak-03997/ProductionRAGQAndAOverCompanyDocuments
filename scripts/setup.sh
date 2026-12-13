#!/usr/bin/env bash
# Creates a clean virtual environment, installs dependencies, runs the tests, builds the index
# and runs the eval suite. Works on macOS and Linux. Requires Python 3.10 to 3.12.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=""
for candidate in python3.12 python3.11 python3.10; do
  if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10-3.12 not found. ChromaDB depends on onnxruntime, which has no wheels for newer Python versions."
  echo "Install one (macOS: brew install python@3.12) and re-run."
  exit 1
fi
echo "Using $($PY --version) at $(command -v $PY)"

rm -rf .venv
"$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo "== tests";   python -m pytest -q
echo "== ingest";  python rag_pipeline.py ingest
echo "== evals";   python evals/run_evals.py
echo
echo "Environment ready. Activate it with:  source .venv/bin/activate"
