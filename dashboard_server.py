"""
dashboard_server.py - local control and monitoring server for mini_frontier.py

Run:  python dashboard_server.py --open        (then use http://127.0.0.1:8765)

Pure standard library HTTP + Server-Sent Events, so the only dependencies are PyTorch and NumPy.
The browser dashboard (dashboard.html) talks to this server:
  GET  /api/state            full snapshot (config, status, history, data, checkpoints)
  GET  /api/events           live event stream (metrics, traces, generation tokens, logs)
  POST /api/data             feed data (built-in docs, pasted or uploaded text; fresh start or fine-tune)
  POST /api/config           model + training settings
  POST /api/model/rebuild    rebuild the model from the current settings
  POST /api/train/{start,pause,resume,stop}
  POST /api/generate         stream generation with a live trace per token; /api/generate/stop
  POST /api/inspect          one traced forward pass over any text
  POST /api/score            per-token loss / perplexity for any text
  POST /api/eval             evaluation suite (loss, perplexity, top-1/top-5 accuracy, speed)
  POST /api/tokenize         tokenizer playground
  POST /api/probe            set the sentence used for the live view during training
  POST /api/checkpoint/{save,load}
"""

import argparse
import json
import math
import os
import queue
import re
import threading
import time
import traceback
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F

import mini_frontier as mf

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(HERE, "checkpoints")
DATA_DIR = os.path.join(HERE, "data")
CTX_SHOW = 32          # how many context tokens the live view shows
LAYER_CODES = {"L": "local", "S": "sparse", "G": "global"}


class Hub:
    """Fan-out of server-sent events to every connected browser tab."""

    def __init__(self):
        self.clients, self.lock = set(), threading.Lock()

    def subscribe(self):
        q = queue.Queue(maxsize=2000)
        with self.lock:
            self.clients.add(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            self.clients.discard(q)

    def publish(self, kind, **payload):
        msg = json.dumps({"type": kind, **payload})
        with self.lock:
            for q in list(self.clients):
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass


class UserError(Exception):
    pass


class Engine:
    def __init__(self, hub, device):
        self.hub, self.device = hub, device
        self.lock = threading.RLock()
        d = mf.Config()
        self.model_cfg = {
            "d_model": d.d_model, "n_layers": d.n_layers, "n_heads": d.n_heads, "n_kv_heads": d.n_kv_heads,
            "max_seq_len": d.max_seq_len, "layer_pattern": "LLLS", "window": d.window,
            "block_size": d.block_size, "top_k_blocks": d.top_k_blocks, "n_experts": d.n_experts,
            "top_k_experts": d.top_k_experts, "n_shared_experts": d.n_shared_experts,
            "d_expert": d.d_expert, "tokenizer_vocab": 512,
        }
        self.train_cfg = {"steps": 600, "batch": 16, "seq": 128, "lr": 3e-3, "warmup": 50,
                          "eval_interval": 50, "probe_interval": 5, "aux_loss_coef": d.aux_loss_coef,
                          "bias_update_rate": d.bias_update_rate, "weight_decay": 0.1}
        self.tok = self.model = self.opt = None
        self.cfg = None
        self.train_data = self.val_data = None
        self.data_info = {"datasets": [], "mode": None}
        self.status, self.step, self.run_start, self.run_end = "empty", 0, 0, 0
        self.history = self._empty_history()
        self.expert_load, self.started_at, self.elapsed = [], None, 0.0
        self.pause_evt = threading.Event()
        self.pause_evt.set()
        self.stop_flag = False
        self.train_thread = None
        self.gen_thread, self.gen_stop = None, False
        self.probe_text = None
        self.last_trace = None
        self.logs = deque(maxlen=300)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _empty_history():
        return {"step": [], "train": [], "lr": [], "aux": [], "imbalance": [], "tps": [],
                "grad_norm": [], "val_step": [], "val": []}

    def log(self, msg, level="info"):
        entry = {"t": time.strftime("%H:%M:%S"), "msg": msg, "level": level}
        self.logs.append(entry)
        self.hub.publish("log", **entry)

    def busy_training(self):
        return self.train_thread is not None and self.train_thread.is_alive()

    def _layer_types(self):
        pattern = self.model_cfg["layer_pattern"].upper()
        n = int(self.model_cfg["n_layers"])
        if not pattern or any(c not in LAYER_CODES for c in pattern):
            raise UserError("Layer pattern may only use L (local), S (sparse) and G (global), e.g. LLLS.")
        return tuple(LAYER_CODES[pattern[i % len(pattern)]] for i in range(n))

    def _make_config(self):
        mc = self.model_cfg
        if mc["d_model"] % mc["n_heads"] or (mc["d_model"] // mc["n_heads"]) % 2:
            raise UserError("Width must divide evenly by heads, with an even per-head size.")
        if mc["n_heads"] % mc["n_kv_heads"]:
            raise UserError("Query heads must be a multiple of key/value heads.")
        if mc["top_k_experts"] > mc["n_experts"]:
            raise UserError("Active experts can't exceed the number of experts.")
        if self.train_cfg["seq"] > mc["max_seq_len"]:
            raise UserError("Training sequence length can't exceed the model's context length.")
        return mf.Config(
            vocab_size=len(self.tok), d_model=mc["d_model"], n_layers=mc["n_layers"], n_heads=mc["n_heads"],
            n_kv_heads=mc["n_kv_heads"], max_seq_len=mc["max_seq_len"], layer_types=self._layer_types(),
            window=mc["window"], block_size=mc["block_size"], top_k_blocks=mc["top_k_blocks"],
            n_experts=mc["n_experts"], top_k_experts=mc["top_k_experts"],
            n_shared_experts=mc["n_shared_experts"], d_expert=mc["d_expert"],
            aux_loss_coef=self.train_cfg["aux_loss_coef"], bias_update_rate=self.train_cfg["bias_update_rate"])

    def _make_optimizer(self):
        tc = self.train_cfg
        return torch.optim.AdamW(self.model.parameters(), lr=tc["lr"], betas=(0.9, 0.95),
                                 weight_decay=tc["weight_decay"])

    # ------------------------------------------------------------------ data
    def load_data(self, source, text=None, name=None, mode="fresh"):
        if self.busy_training():
            raise UserError("Pause or stop training before changing data.")
        if source == "builtin":
            text, name = mf.load_corpus(None), "Python documentation (built in)"
        elif not text or not text.strip():
            raise UserError("The text is empty. Paste some text or choose a file.")
        name = name or "pasted text"
        if source != "builtin":
            os.makedirs(DATA_DIR, exist_ok=True)
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:60] or "data"
            with open(os.path.join(DATA_DIR, safe if safe.endswith(".txt") else safe + ".txt"), "w",
                      encoding="utf-8") as f:
                f.write(text)

        with self.lock:
            if mode == "finetune":
                if self.model is None:
                    raise UserError("There's no model to fine-tune yet. Load data with 'Start fresh' first.")
                ids = torch.tensor(self.tok.encode(text), dtype=torch.long)
                self.train_data, self.val_data = self._split(ids)
                self.data_info = {"datasets": [{"name": name, "chars": len(text)}], "mode": "finetune",
                                  "chars": len(text), "tokens": len(ids), "text": text}
                self.log(f"Fine-tuning data: {name} ({len(text):,} chars -> {len(ids):,} tokens). "
                         f"Model and tokenizer kept.")
            else:
                if mode == "append" and self.data_info.get("text"):
                    datasets = self.data_info["datasets"] + [{"name": name, "chars": len(text)}]
                    text = self.data_info["text"] + mf.EOT + text
                else:
                    datasets = [{"name": name, "chars": len(text)}]
                t0 = time.time()
                tok = mf.BPETokenizer()
                sample = text if len(text) <= 300_000 else text[:300_000]
                tok.train(sample, vocab_size=int(self.model_cfg["tokenizer_vocab"]))
                ids = torch.tensor(tok.encode(text), dtype=torch.long)
                split = self._split(ids)               # validate before replacing anything
                self.tok = tok
                self.train_data, self.val_data = split
                self.data_info = {"datasets": datasets, "mode": "fresh", "chars": len(text),
                                  "tokens": len(ids), "text": text}
                self.log(f"Data loaded: {name}. Tokenizer trained in {time.time() - t0:.1f}s "
                         f"({len(tok)} tokens in vocabulary). {len(text):,} chars -> {len(ids):,} tokens.")
                self._build_model()
        self.probe()
        self.publish_state()

    def _split(self, ids):
        """90/10 train/validation split; raises if there isn't enough text to train on."""
        need = 2 * (self.train_cfg["seq"] + 2)
        if len(ids) < need * 2:
            raise UserError(f"That text is too short: it makes {len(ids)} tokens, and training needs at "
                            f"least {need * 2}. Add more text or lower the sequence length.")
        split = int(0.9 * len(ids))
        if len(ids) - split < need:
            split = len(ids) - need
        return ids[:split], ids[split:]

    # ------------------------------------------------------------------ model
    def _build_model(self):
        self.cfg = self._make_config()
        self.built_model_cfg = dict(self.model_cfg)
        torch.manual_seed(0)
        self.model = mf.MiniFrontierLM(self.cfg).to(self.device)
        self.opt = self._make_optimizer()
        self.step = self.run_start = self.run_end = 0
        self.history = self._empty_history()
        self.expert_load, self.elapsed = [], 0.0
        self.status = "ready"
        total, active = self.model.param_counts()
        self.log(f"Model built: {total:,} parameters, {active:,} active per token, layers "
                 f"{'/'.join(self.cfg.layer_types)}.")

    def rebuild(self):
        if self.busy_training():
            raise UserError("Stop training before rebuilding the model.")
        if self.tok is None:
            raise UserError("Load data first; the tokenizer decides the vocabulary size.")
        with self.lock:
            self._make_config()                      # validate settings before touching anything
            if int(self.model_cfg["tokenizer_vocab"]) != len(self.tok.vocab):
                text = self.data_info.get("text")
                if text is None:
                    raise UserError("Vocabulary size can only change after loading data with 'Start fresh'.")
                self.log("Vocabulary size changed: retraining the tokenizer on the current data.")
                tok = mf.BPETokenizer()
                tok.train(text[:300_000], vocab_size=int(self.model_cfg["tokenizer_vocab"]))
                split = self._split(torch.tensor(tok.encode(text), dtype=torch.long))
                self.tok = tok
                self.train_data, self.val_data = split
                self.data_info["tokens"] = len(split[0]) + len(split[1])
            self._build_model()
        self.probe()
        self.publish_state()

    def set_config(self, model_cfg=None, train_cfg=None):
        ints = {"d_model", "n_layers", "n_heads", "n_kv_heads", "max_seq_len", "window", "block_size",
                "top_k_blocks", "n_experts", "top_k_experts", "n_shared_experts", "d_expert",
                "tokenizer_vocab", "steps", "batch", "seq", "warmup", "eval_interval", "probe_interval"}
        new_model, new_train = dict(self.model_cfg), dict(self.train_cfg)   # apply atomically
        for src, dst in ((model_cfg, new_model), (train_cfg, new_train)):
            for k, v in (src or {}).items():
                if k not in dst:
                    continue
                if k == "layer_pattern":
                    pattern = str(v).upper().replace(" ", "")
                    if not pattern or any(c not in LAYER_CODES for c in pattern):
                        raise UserError("Layer pattern may only use L (local), S (sparse) and G (global), "
                                        "for example LLLS.")
                    dst[k] = pattern
                else:
                    try:
                        val = int(float(v)) if k in ints else float(v)
                    except (TypeError, ValueError):
                        raise UserError(f"{k.replace('_', ' ')} must be a number.")
                    if val < 0 or (val == 0 and k not in ("weight_decay", "aux_loss_coef", "bias_update_rate")):
                        raise UserError(f"{k.replace('_', ' ')} must be positive.")
                    dst[k] = val
        if self.busy_training() and (new_train["batch"] != self.train_cfg["batch"]
                                     or new_train["seq"] != self.train_cfg["seq"]):
            raise UserError("Pause or stop training before changing batch size or sequence length.")
        self.model_cfg, self.train_cfg = new_model, new_train
        if self.cfg is not None and self.train_cfg["seq"] > self.cfg.max_seq_len:
            self.train_cfg["seq"] = self.cfg.max_seq_len
            self.log(f"Sequence length capped at the model's context length ({self.cfg.max_seq_len}).", "warn")
        if self.model is not None:  # live-adjustable settings
            self.model.cfg.aux_loss_coef = self.train_cfg["aux_loss_coef"]
            self.model.cfg.bias_update_rate = self.train_cfg["bias_update_rate"]
        self.log("Settings updated." + (" Model settings take effect when you rebuild the model."
                                         if model_cfg else ""))
        self.publish_state()

    # ------------------------------------------------------------------ training
    def lr_at(self, step):
        tc = self.train_cfg
        if step < tc["warmup"]:
            return tc["lr"] * (step + 1) / tc["warmup"]
        span = max(1, self.run_end - max(self.run_start, tc["warmup"]))
        p = min(1.0, max(0.0, (step - max(self.run_start, tc["warmup"])) / span))
        return tc["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def start(self):
        if self.busy_training():
            raise UserError("Training is already running.")
        if self.model is None:
            self.log("No data loaded yet: using the built-in Python documentation.")
            self.load_data("builtin")
        self.run_start, self.run_end = self.step, self.step + int(self.train_cfg["steps"])
        self.stop_flag = False
        self.pause_evt.set()
        self.status = "training"
        self.train_thread = threading.Thread(target=self._train_loop, daemon=True)
        self.train_thread.start()
        self.log(f"Training started: steps {self.run_start} to {self.run_end}.")
        self.publish_status()

    def pause(self):
        if self.status == "training":
            self.pause_evt.clear()
            self.status = "paused"
            self.log(f"Paused at step {self.step}.")
            self.publish_status()

    def resume(self):
        if self.status == "paused":
            self.status = "training"
            self.pause_evt.set()
            self.log("Resumed.")
            self.publish_status()

    def stop(self):
        if self.busy_training():
            self.stop_flag = True
            self.pause_evt.set()

    def _train_loop(self):
        tc = self.train_cfg
        t_mark, tokens_since, last_publish = time.time(), 0, 0.0
        try:
            while self.step < self.run_end and not self.stop_flag:
                if not self.pause_evt.is_set():
                    self.pause_evt.wait()
                    t_mark, tokens_since = time.time(), 0
                    continue
                t0 = time.time()
                with self.lock:
                    self.model.train()
                    lr = self.lr_at(self.step)
                    for g in self.opt.param_groups:
                        g["lr"] = lr
                    x, y = mf.get_batch(self.train_data, tc["batch"], tc["seq"], self.device)
                    _, losses = self.model(x, y)
                    self.opt.zero_grad(set_to_none=True)
                    losses["total"].backward()
                    gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0).item()
                    self.opt.step()
                    for b in self.model.blocks:
                        b.moe.update_bias()
                    self.step += 1
                    imb = mf.expert_imbalance(self.model)
                    loads = [(b.moe.load / b.moe.load.sum()).tolist() for b in self.model.blocks]
                self.elapsed += time.time() - t0
                tokens_since += tc["batch"] * tc["seq"]
                now = time.time()
                tps = tokens_since / max(1e-6, now - t_mark)
                if now - t_mark > 2:
                    t_mark, tokens_since = now, 0
                h = self.history
                for k, v in (("step", self.step), ("train", losses["ce"].item()), ("lr", lr),
                             ("aux", losses["aux"].item()), ("imbalance", imb), ("tps", tps), ("grad_norm", gn)):
                    h[k].append(round(v, 6) if isinstance(v, float) else v)
                self.expert_load = loads
                self.hub.publish("metric", step=self.step, train=h["train"][-1], lr=lr, aux=h["aux"][-1],
                                 imbalance=imb, tps=tps, grad_norm=gn, elapsed=self.elapsed,
                                 run_end=self.run_end)
                if now - last_publish > 0.5:
                    self.hub.publish("experts", step=self.step, load=loads)
                    last_publish = now
                if self.step % tc["eval_interval"] == 0 or self.step == self.run_end:
                    self._eval_val()
                if self.step % tc["probe_interval"] == 0:
                    self.probe()
            self.status = "stopped" if self.stop_flag else "done"
            self.log(("Stopped" if self.stop_flag else "Finished") + f" at step {self.step}.",
                     "warn" if self.stop_flag else "good")
        except Exception as e:  # surface crashes in the dashboard instead of dying silently
            self.status = "error"
            self.log(f"Training crashed: {e}", "error")
            traceback.print_exc()
        self.publish_status()

    def _eval_val(self):
        with self.lock:
            v = mf.evaluate(self.model, self.val_data, self.train_cfg["batch"],
                            min(self.train_cfg["seq"], len(self.val_data) - 2), self.device, n=10)
        self.history["val_step"].append(self.step)
        self.history["val"].append(round(v, 5))
        self.hub.publish("val", step=self.step, val=v)

    # ------------------------------------------------------------------ live view (traces)
    def _probe_ids(self):
        if self.probe_text:
            ids = self.tok.encode(self.probe_text)
            if len(ids) >= 2:
                return ids[-(self.cfg.max_seq_len + 1):]
        n = min(64, len(self.val_data) - 1)
        return self.val_data[:n + 1].tolist()

    def probe(self):
        """Run the probe sentence through the model and broadcast what every stage did."""
        if self.model is None:
            return
        with self.lock:
            ids = self._probe_ids()
            ctx, target = ids[:-1], ids[-1]
            self.model.eval()
            logits, tr = self.model.trace_forward(torch.tensor([ctx], device=self.device))
            payload = self.format_trace(ctx, logits, tr)
            probs = payload.pop("_probs")
            payload["target"] = {"t": self.tok.decode([target]), "p": round(probs[target].item(), 4),
                                 "rank": int((probs > probs[target]).sum().item()) + 1}
        self.publish_trace("probe", payload)

    def inspect(self, text):
        if self.model is None:
            raise UserError("Load data and build a model first.")
        with self.lock:
            ids = self.tok.encode(text)[-self.cfg.max_seq_len:]
            if not ids:
                raise UserError("Type some text to inspect.")
            self.model.eval()
            logits, tr = self.model.trace_forward(torch.tensor([ids], device=self.device))
            payload = self.format_trace(ids, logits, tr)
            payload.pop("_probs")
        self.publish_trace("inspect", payload)
        return payload

    def format_trace(self, ids, logits, tr):
        dec = [self.tok.decode([i]) for i in ids]
        T = len(ids)
        show = min(CTX_SHOW, T)
        layers = []
        for i, L in enumerate(tr["layers"]):
            w, allowed = L["attn"]["weights"], L["attn"]["allowed"]          # (H, T)
            shown = w[:, -show:]
            beyond = (w[:, :-show].sum(-1) if T > show else torch.zeros(w.size(0)))
            any_head = allowed.any(0)
            far = [j for j in range(T) if any_head[j] and T - 1 - j >= self.cfg.window]
            blocks = sorted({j // self.cfg.block_size for j in far})
            layers.append({
                "index": i, "type": L["type"],
                "heads": [[round(x, 4) for x in row] for row in shown.tolist()],
                "allowed": [[int(x) for x in row] for row in allowed[:, -show:].tolist()],
                "beyond": [round(x, 4) for x in beyond.tolist()],
                "attended_frac": round(allowed.float().mean().item(), 3),
                "blocks": blocks,
                "experts": {"affinity": [round(x, 4) for x in L["moe"]["affinity"].tolist()],
                            "chosen": L["moe"]["choice"].tolist(),
                            "gates": [round(x, 4) for x in L["moe"]["gates"].tolist()]},
                "writes": {k: round(v, 4) for k, v in L["block"].items()},
            })
        probs = F.softmax(logits[0, -1].float(), dim=-1).cpu()
        top_p, top_i = probs.topk(10)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
        emb = tr["embed"]
        return {
            "tokens": dec[-show:], "token_ids": ids[-show:], "context_len": T,
            "embed": {"norm": round(emb.norm().item(), 4), "vec": [round(x, 4) for x in emb[:32].tolist()]},
            "layers": layers,
            "output": {"top": [{"t": self.tok.decode([i]), "id": i, "p": round(p, 4)}
                               for p, i in zip(top_p.tolist(), top_i.tolist())],
                       "entropy": round(entropy, 4)},
            "config": {"window": self.cfg.window, "block_size": self.cfg.block_size},
            "_probs": probs,
        }

    def set_probe(self, text):
        self.probe_text = (text or "").strip() or None
        self.log("Live view will follow " + ("your sentence." if self.probe_text else "a held-out sample."))
        if self.model is not None and not self.busy_training():
            self.probe()

    # ------------------------------------------------------------------ generation
    def generate(self, prompt, max_tokens=80, temperature=0.8, top_p=0.9, delay_ms=120, trace=True):
        if self.model is None:
            raise UserError("Load data and build a model first.")
        if self.gen_thread is not None and self.gen_thread.is_alive():
            raise UserError("Already generating. Stop it first.")
        ids = self.tok.encode(prompt or "")
        if not ids:
            raise UserError("Type a prompt first.")
        self.gen_stop = False
        self.gen_thread = threading.Thread(
            target=self._gen_loop, args=(ids, int(max_tokens), float(temperature), float(top_p),
                                         int(delay_ms), bool(trace)), daemon=True)
        self.gen_thread.start()

    def _gen_loop(self, ids, max_tokens, temperature, top_p, delay_ms, trace):
        self.hub.publish("gen_start", prompt=self.tok.decode(ids))
        out, t0 = list(ids), time.time()
        try:
            for k in range(max_tokens):
                if self.gen_stop:
                    break
                with self.lock:
                    self.model.eval()
                    ctx = out[-self.cfg.max_seq_len:]
                    x = torch.tensor([ctx], device=self.device)
                    if trace:
                        logits, tr = self.model.trace_forward(x)
                        payload = self.format_trace(ctx, logits, tr)
                        payload.pop("_probs")
                    else:
                        logits, _ = self.model(x)
                        payload = None
                    probs = F.softmax(logits[0, -1].float() / max(temperature, 1e-4), dim=-1)
                    p_sorted, i_sorted = probs.sort(descending=True)
                    keep = p_sorted.cumsum(-1) - p_sorted <= top_p
                    p_keep = p_sorted * keep
                    pick = torch.multinomial(p_keep / p_keep.sum(), 1).item()
                    nxt, p_nxt = i_sorted[pick].item(), p_sorted[pick].item()
                out.append(nxt)
                piece = self.tok.decode([nxt])
                msg = {"index": k, "t": piece, "id": nxt, "p": round(p_nxt, 4)}
                if payload is not None:
                    payload["sampled"] = {"t": piece, "id": nxt, "p": round(p_nxt, 4)}
                    self.publish_trace("generate", payload)
                self.hub.publish("gen_token", **msg)
                if delay_ms:
                    time.sleep(delay_ms / 1000)
                if nxt == self.tok.special.get(mf.EOT):
                    break
            n = len(out) - len(ids)
            self.hub.publish("gen_end", text=self.tok.decode(out[len(ids):]), tokens=n,
                             seconds=round(time.time() - t0, 2), stopped=self.gen_stop)
        except Exception as e:
            self.log(f"Generation failed: {e}", "error")
            self.hub.publish("gen_end", text="", tokens=0, seconds=0, stopped=True)

    # ------------------------------------------------------------------ evaluation
    def score(self, text):
        if self.model is None:
            raise UserError("Load data and build a model first.")
        ids = self.tok.encode(text or "")
        if len(ids) < 2:
            raise UserError("Score needs at least two tokens of text.")
        L = self.cfg.max_seq_len
        rows, losses = [{"t": self.tok.decode([ids[0]]), "loss": None}], []
        with self.lock:
            self.model.eval()
            with torch.no_grad():
                for s in range(0, len(ids) - 1, L):
                    chunk = ids[s:s + L + 1]
                    if len(chunk) < 2:
                        break
                    x = torch.tensor([chunk[:-1]], device=self.device)
                    y = torch.tensor(chunk[1:], device=self.device)
                    logits, _ = self.model(x)
                    logp = F.log_softmax(logits[0].float(), dim=-1)
                    nll = -logp.gather(-1, y.view(-1, 1)).squeeze(-1)
                    pred = logits[0].argmax(-1)
                    for j in range(len(y)):
                        rows.append({"t": self.tok.decode([y[j].item()]), "loss": round(nll[j].item(), 4),
                                     "p": round(math.exp(-nll[j].item()), 4),
                                     "pred": self.tok.decode([pred[j].item()]),
                                     "hit": bool(pred[j].item() == y[j].item())})
                        losses.append(nll[j].item())
        mean = sum(losses) / len(losses)
        return {"tokens": rows, "mean_loss": round(mean, 4), "perplexity": round(math.exp(mean), 3),
                "bits_per_char": round(sum(losses) / math.log(2) / max(1, len(text)), 4),
                "top1": round(sum(r["hit"] for r in rows[1:]) / len(losses), 4), "n": len(losses)}

    def eval_suite(self):
        if self.model is None:
            raise UserError("Load data and build a model first.")
        tc = self.train_cfg
        out = {}
        with self.lock:
            self.model.eval()
            with torch.no_grad():
                for split, data in (("val", self.val_data), ("train", self.train_data)):
                    seq = min(tc["seq"], len(data) - 2)
                    tot = top1 = top5 = n = 0.0
                    for _ in range(10):
                        x, y = mf.get_batch(data, tc["batch"], seq, self.device)
                        logits, losses = self.model(x, y)
                        tot += losses["ce"].item()
                        t5 = logits.topk(5, dim=-1).indices
                        top1 += (t5[..., 0] == y).float().sum().item()
                        top5 += (t5 == y.unsqueeze(-1)).any(-1).float().sum().item()
                        n += y.numel()
                    loss = tot / 10
                    out[split] = {"loss": round(loss, 4), "perplexity": round(math.exp(loss), 2),
                                  "top1": round(top1 / n, 4), "top5": round(top5 / n, 4)}
                x = torch.tensor([self.val_data[:64].tolist()], device=self.device)
                t0 = time.time()
                for _ in range(20):
                    self.model(x)
                out["speed"] = {"forward_ms": round((time.time() - t0) / 20 * 1000, 2)}
        out["step"] = self.step
        out["gap"] = round(out["val"]["loss"] - out["train"]["loss"], 4)
        out["uniform_loss"] = round(math.log(len(self.tok)), 4)
        self.log(f"Eval at step {self.step}: val loss {out['val']['loss']} (perplexity "
                 f"{out['val']['perplexity']}), top-1 {out['val']['top1']:.1%}, top-5 {out['val']['top5']:.1%}.")
        return out

    def tokenize(self, text):
        if self.tok is None:
            raise UserError("Load data first; the tokenizer is trained on it.")
        ids = self.tok.encode(text or "")
        return {"tokens": [{"id": i, "t": self.tok.decode([i])} for i in ids],
                "chars": len(text or ""), "n": len(ids)}

    # ------------------------------------------------------------------ checkpoints
    @staticmethod
    def list_checkpoints():
        if not os.path.isdir(CKPT_DIR):
            return []
        items = []
        for f in sorted(os.listdir(CKPT_DIR)):
            if f.endswith(".pt"):
                p = os.path.join(CKPT_DIR, f)
                items.append({"name": f[:-3], "size_kb": round(os.path.getsize(p) / 1024),
                              "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p)))})
        return items

    def save(self, name):
        if self.model is None:
            raise UserError("There's no model to save yet.")
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", name or "").strip("_") or f"step{self.step}"
        os.makedirs(CKPT_DIR, exist_ok=True)
        with self.lock:
            torch.save({"model_cfg": self.model_cfg, "train_cfg": self.train_cfg, "step": self.step,
                        "state_dict": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                        "merges": {list(k).__str__(): v for k, v in self.tok.merges.items()},
                        "special": self.tok.special, "history": self.history,
                        "data_info": {k: v for k, v in self.data_info.items() if k != "text"},
                        "elapsed": self.elapsed}, os.path.join(CKPT_DIR, name + ".pt"))
        self.log(f"Saved checkpoint '{name}' at step {self.step}.", "good")
        self.publish_state()

    def load(self, name):
        if self.busy_training():
            raise UserError("Stop training before loading a checkpoint.")
        path = os.path.join(CKPT_DIR, os.path.basename(name) + ".pt")
        if not os.path.exists(path):
            raise UserError(f"No checkpoint named '{name}'.")
        ck = torch.load(path, map_location=self.device, weights_only=False)
        with self.lock:
            merges = {tuple(json.loads(k)): v for k, v in ck["merges"].items()}
            self.tok = mf.BPETokenizer.from_merges(merges, ck["special"])
            self.model_cfg.update(ck["model_cfg"])
            self.train_cfg.update(ck["train_cfg"])
            self.cfg = self._make_config()
            self.built_model_cfg = dict(self.model_cfg)
            self.model = mf.MiniFrontierLM(self.cfg).to(self.device)
            self.model.load_state_dict(ck["state_dict"])
            self.opt = self._make_optimizer()
            self.opt.load_state_dict(ck["optimizer"])
            self.step = self.run_start = self.run_end = ck["step"]
            self.history, self.elapsed = ck["history"], ck.get("elapsed", 0.0)
            # Re-encode the current dataset with the checkpoint's tokenizer (built-in docs if none loaded).
            text = self.data_info.get("text")
            if text is None:
                text = mf.load_corpus(None)
                self.data_info = {"datasets": [{"name": "Python documentation (built in)", "chars": len(text)}],
                                  "mode": "fresh", "chars": len(text), "text": text}
            self.train_data, self.val_data = self._split(torch.tensor(self.tok.encode(text), dtype=torch.long))
            self.data_info["tokens"] = len(self.train_data) + len(self.val_data)
            self.status = "ready"
        self.log(f"Loaded checkpoint '{name}' (step {self.step}).", "good")
        self.probe()
        self.publish_state()

    # ------------------------------------------------------------------ state
    def snapshot(self):
        params = self.model.param_counts() if self.model is not None else (0, 0)
        info = {k: v for k, v in self.data_info.items() if k != "text"}
        if self.tok is not None:
            info["vocab"] = len(self.tok)
            info["first_merges"] = [self.tok.vocab[i].decode("utf-8", "replace") for i in range(256, min(
                256 + 24, len(self.tok.vocab)))]
            if self.train_data is not None:
                info["train_tokens"], info["val_tokens"] = len(self.train_data), len(self.val_data)
                if info.get("chars") and info.get("tokens"):
                    info["chars_per_token"] = round(info["chars"] / info["tokens"], 3)
        return {
            "status": self.status, "step": self.step, "run_start": self.run_start, "run_end": self.run_end,
            "elapsed": self.elapsed, "device": str(self.device), "torch": torch.__version__,
            "threads": torch.get_num_threads(), "model_cfg": self.model_cfg, "train_cfg": self.train_cfg,
            "rebuild_pending": self.model is not None and self.model_cfg != getattr(self, "built_model_cfg", None),
            "layer_types": list(self.cfg.layer_types) if self.cfg else [],
            "densities": [round(b.attn.density, 3) for b in self.model.blocks] if self.model else [],
            "params": {"total": params[0], "active": params[1]}, "data": info, "history": self.history,
            "expert_load": self.expert_load, "logs": list(self.logs)[-80:],
            "checkpoints": self.list_checkpoints(), "probe_text": self.probe_text,
            "generating": bool(self.gen_thread and self.gen_thread.is_alive()),
            "last_trace": self.last_trace,
        }

    def publish_state(self):
        self.hub.publish("state", state=self.snapshot())

    def publish_trace(self, source, payload):
        self.last_trace = {"source": source, "step": self.step, **payload}
        self.hub.publish("trace", **self.last_trace)

    def publish_status(self):
        self.hub.publish("status", status=self.status, step=self.step, run_end=self.run_end,
                         elapsed=self.elapsed)


# ---------------------------------------------------------------------- HTTP layer
def make_handler(engine, hub):
    routes = {
        "/api/data": lambda b: engine.load_data(b.get("source", "text"), b.get("text"), b.get("name"),
                                                b.get("mode", "fresh")),
        "/api/config": lambda b: engine.set_config(b.get("model"), b.get("train")),
        "/api/model/rebuild": lambda b: engine.rebuild(),
        "/api/train/start": lambda b: engine.start(),
        "/api/train/pause": lambda b: engine.pause(),
        "/api/train/resume": lambda b: engine.resume(),
        "/api/train/stop": lambda b: engine.stop(),
        "/api/generate": lambda b: engine.generate(b.get("prompt"), b.get("max_tokens", 80),
                                                   b.get("temperature", 0.8), b.get("top_p", 0.9),
                                                   b.get("delay_ms", 120), b.get("trace", True)),
        "/api/generate/stop": lambda b: setattr(engine, "gen_stop", True),
        "/api/inspect": lambda b: engine.inspect(b.get("text", "")),
        "/api/score": lambda b: engine.score(b.get("text", "")),
        "/api/eval": lambda b: engine.eval_suite(),
        "/api/tokenize": lambda b: engine.tokenize(b.get("text", "")),
        "/api/probe": lambda b: engine.set_probe(b.get("text")),
        "/api/checkpoint/save": lambda b: engine.save(b.get("name")),
        "/api/checkpoint/load": lambda b: engine.load(b.get("name", "")),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html", "/dashboard.html"):
                with open(os.path.join(HERE, "dashboard.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._send(200, engine.snapshot())
            if path == "/api/events":
                return self._stream()
            self._send(404, {"error": "Not found"})

        def do_POST(self):
            path = self.path.split("?")[0]
            if path not in routes:
                return self._send(404, {"error": "Unknown endpoint"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                result = routes[path](body)
                self._send(200, result if isinstance(result, dict) else {"ok": True})
            except UserError as e:
                self._send(400, {"error": str(e)})
            except Exception as e:
                traceback.print_exc()
                engine.log(f"{path} failed: {e}", "error")
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            q = hub.subscribe()
            try:
                self.wfile.write(b"retry: 2000\n\n")
                self.wfile.flush()
                while True:
                    try:
                        msg = q.get(timeout=15)
                        self.wfile.write(b"data: " + msg.encode() + b"\n\n")
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                hub.unsubscribe(q)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Dashboard for mini_frontier.py")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--open", action="store_true", help="open the dashboard in your browser")
    ap.add_argument("--no-preload", action="store_true", help="don't load the built-in data at startup")
    args = ap.parse_args()

    device = mf.pick_device(args.device)
    hub = Hub()
    engine = Engine(hub, device)
    if not args.no_preload:
        print("Preparing the built-in dataset and tokenizer...")
        engine.load_data("builtin")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, hub))
    server.daemon_threads = True
    url = f"http://{args.host}:{args.port}"
    print(f"\n  mini-frontier-llm dashboard running at {url}  (PyTorch {torch.__version__} on {device})")
    print("  Keep this window open while you use the dashboard. Press Ctrl+C to quit.\n")
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
