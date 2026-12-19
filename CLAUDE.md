# mini-frontier-llm

Toy frontier-style LLM (`mini_frontier.py`) plus a local training dashboard
(`dashboard_server.py` serving `dashboard.html`). Only dependencies: PyTorch and NumPy.

## Running

- Windows: `start_dashboard.bat` (finds Python 3.10+, creates `.venv`, installs requirements, starts
  the server on http://127.0.0.1:8765 and opens the browser).
- macOS/Linux: `bash start_dashboard.sh`.
- Manual: activate `.venv`, then `python dashboard_server.py --open` (flags: `--port`, `--device
  auto|cpu|cuda|mps`, `--no-preload`).
- Standalone smoke test without the dashboard: `python mini_frontier.py --steps 50` must print five
  `[ok]` lines and finish without a traceback.

## Architecture

- `mini_frontier.py`: tokenizer, model, `trace_forward()` (records per-layer attention for the last
  token, expert routing, residual writes, embedding) used by the live view.
- `dashboard_server.py`: `Engine` holds tokenizer/model/optimizer and runs training in a background
  thread guarded by an `RLock`; generation and evaluation interleave between steps. `Hub` fans
  server-sent events (`metric`, `val`, `experts`, `trace`, `gen_*`, `log`, `state`, `status`) to the
  page. All POST endpoints are listed in the module docstring.
- `dashboard.html`: single file, vanilla JS, no CDN. Charts are hand-drawn SVG; attention heatmaps are
  canvas.

## Conventions

- Keep the dashboard dependency-free so it works offline.
- Validate settings before mutating engine state (see `_split`, `set_config`) so a bad input never
  leaves tokenizer and model out of sync.
- After changing the server or page, restart the server and reload the page; run the smoke test.
- `checkpoints/` and `data/` are generated at runtime.
