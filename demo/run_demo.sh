#!/bin/sh
# Starts the live demo at http://localhost:8501
# Uses the demo environment (outside iCloud) if present, otherwise the project's .venv.
cd "$(dirname "$0")" || exit 1
PY="$HOME/.venvs/cse543-demo/bin/python"
[ -x "$PY" ] || PY="../.venv/bin/python"
[ -f data/stream.parquet ] || "$PY" build_demo_data.py || exit 1
exec "$PY" -m streamlit run app.py
