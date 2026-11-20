#!/bin/sh
# Starts the live demo at http://localhost:8501
# Uses the demo environment (outside iCloud) if present, otherwise the project's .venv.
# The data bundle lives in ~/.cse543-demo/data, outside the repo, so iCloud or other folder sync
# can't offload it; set DEMO_DATA to put it somewhere else.
cd "$(dirname "$0")" || exit 1
PY="$HOME/.venvs/cse543-demo/bin/python"
[ -x "$PY" ] || PY="../.venv/bin/python"
export DEMO_DATA="${DEMO_DATA:-$HOME/.cse543-demo/data}"
[ -f "$DEMO_DATA/stream.parquet" ] || "$PY" build_demo_data.py || exit 1
exec "$PY" -m streamlit run app.py
