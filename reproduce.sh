#!/usr/bin/env bash
# Rebuild and regenerate the thread-scaling benchmark. Usage: ./reproduce.sh [RUNS]
set -euo pipefail
cd "$(dirname "$0")"
RUNS="${1:-8}"
make >/dev/null
caffeinate -dimsu ./bin/bench --runs "$RUNS" > results/bench.jsonl
.venv/bin/python tools/analyze.py
.venv/bin/python tools/verify.py
echo "regenerated; see bench_results/frontier.md"
