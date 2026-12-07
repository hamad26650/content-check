#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python3}"
if ! "$python_bin" -c 'import fastapi,uvicorn' >/dev/null 2>&1; then
  "$python_bin" -m pip install -r requirements.txt
fi
if [ ! -d frontend/node_modules ]; then npm --prefix frontend ci; fi
"$python_bin" scripts/serve.py &
service_pid=$!
cleanup() { kill "$service_pid" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
ready=0
for _ in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:5173 >/dev/null && curl -fsS http://127.0.0.1:8000/api/v1/health >/dev/null; then ready=1; break; fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then echo 'Local services did not become ready within 60 seconds.' >&2; exit 1; fi
if command -v xdg-open >/dev/null; then xdg-open http://127.0.0.1:5173 >/dev/null 2>&1 &
elif command -v open >/dev/null; then open http://127.0.0.1:5173
else echo 'Open http://127.0.0.1:5173 in your browser.'; fi
wait "$service_pid"
