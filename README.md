# mini-frontier-llm

A tiny language model built from scratch with the same building blocks frontier labs use, plus a local
dashboard to train it, feed it data, evaluate it, and watch it work in real time.

## Start it

- **Windows:** double-click `start_dashboard.bat`
- **macOS / Linux:** `bash start_dashboard.sh`

The first run creates a virtual environment in `.venv` and installs PyTorch and NumPy (about 200 MB).
Then the dashboard opens at http://127.0.0.1:8765. Keep the server window open while you use it.

## What the dashboard does

| Area | What you can do |
|---|---|
| Top bar | Start, pause, resume, stop training; live step, losses, tokens per second, time left |
| Model at work | Live pipeline: tokenizer, embedding, every layer's attention and expert routing, next-token prediction. Updates during training (a probe sentence), during generation (every token), or for any text you inspect. Click a layer to see what it attends to in the context strip. |
| Charts | Train and validation loss, learning rate, gradient norm, router imbalance, expert load per layer |
| Data | Built-in Python docs, your own files, or pasted text. Start fresh, add to the current data, or fine-tune the current model. Tokenizer playground. |
| Model | Width, layers, layer pattern (L sliding window, S sparse, G full), heads, experts, vocabulary; rebuild |
| Training | Steps, batch, sequence length, learning rate, warmup, weight decay, balancing settings |
| Evaluate | Streamed generation with confidence shading; per-token scoring of any passage (perplexity, surprisal); evaluation runs table (validation loss, perplexity, top-1/top-5 accuracy, overfitting gap) |
| Checkpoints | Save and load weights, optimizer, tokenizer and history (`checkpoints/`) |

## Files

| File | Purpose |
|---|---|
| `mini_frontier.py` | The model: BPE tokenizer, RoPE, GQA, sliding-window and block-sparse attention, mixture of experts, training loop. Also runs standalone: `python mini_frontier.py` |
| `dashboard_server.py` | Local server (standard library HTTP + server-sent events) that runs training in the background |
| `dashboard.html` | The dashboard page, no external dependencies |
| `start_dashboard.bat` / `.sh` | One-step setup and launch |
| `sample_output.txt` | Reference command-line run: validation loss 6.22 to 2.54 in 600 steps on 2 CPU cores |

## Command-line use

```
.venv\Scripts\python mini_frontier.py --steps 600          (Windows)
.venv/bin/python mini_frontier.py --data mytext.txt          (macOS / Linux)
python dashboard_server.py --port 8765 --device cpu --open
```
