#!/usr/bin/env bash
# macOS / Linux: set up once, then start the dashboard at http://127.0.0.1:8765
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
if ! .venv/bin/python -c "import torch, numpy" 2>/dev/null; then
  echo "Installing PyTorch and NumPy (first run only)..."
  .venv/bin/python -m pip install --upgrade pip -q
  if [[ "$(uname)" == "Linux" ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv/bin/python -m pip install numpy
  else
    .venv/bin/python -m pip install -r requirements.txt
  fi
fi
exec .venv/bin/python dashboard_server.py --open "$@"
