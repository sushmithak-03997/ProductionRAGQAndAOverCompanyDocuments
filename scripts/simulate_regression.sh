#!/usr/bin/env bash
# Apply a deliberate regression to the working tree, run the same commands CI runs, then restore.
#   scripts/simulate_regression.sh quality   # an over-strict answer gate: correct answers get refused
#   scripts/simulate_regression.sh leak      # keyword index built over ALL chunks: the classic ACL bug
set -u
cd "$(dirname "$0")/.."
export ANONYMIZED_TELEMETRY=False PYTHONWARNINGS=ignore
case "${1:-}" in
  quality) cp config.py /tmp/config.bak
           sed -i 's/RAG_MIN_SUPPORT", "0.5"/RAG_MIN_SUPPORT", "0.95"/' config.py
           git diff --no-index --stat /tmp/config.bak config.py | cat ;;
  leak)    cp rag_pipeline.py /tmp/rag_pipeline.bak
           sed -i 's/ids = \[cid for cid, c in self.chunks.items() if role in c.allowed_roles\]/ids = [cid for cid, c in self.chunks.items()]/' rag_pipeline.py
           git diff --no-index --stat /tmp/rag_pipeline.bak rag_pipeline.py | cat ;;
  *) echo "usage: $0 quality|leak"; exit 2 ;;
esac
python rag_pipeline.py ingest >/dev/null && python evals/run_evals.py --out /tmp/regression_results
status=$?
# restore
[ -f /tmp/config.bak ] && mv /tmp/config.bak config.py
[ -f /tmp/rag_pipeline.bak ] && mv /tmp/rag_pipeline.bak rag_pipeline.py
python rag_pipeline.py ingest >/dev/null
echo; echo "eval exit code with the regression: $status   (CI would be: $([ $status -ne 0 ] && echo RED || echo green))"
exit 0
