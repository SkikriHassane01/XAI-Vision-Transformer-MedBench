#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-api}"

case "$MODE" in
  api)
    exec uvicorn src.api.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" --reload
    ;;
  benchmark)
    shift || true
    exec python3 -m src.training.benchmark "$@"
    ;;
  test)
    exec pytest -v
    ;;
  *)
    echo "Usage: $0 {api|benchmark [args...]|test}"
    exit 1
    ;;
esac
