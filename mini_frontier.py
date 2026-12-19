"""
mini_frontier.py - a small, from-scratch version of the modern frontier-LLM pipeline.

    raw text
      -> byte-level BPE tokenizer            (Section 1)
      -> token embeddings                    (Section 2)
      -> N x transformer block               (Sections 3-6)
           RMSNorm -> attention (GQA + RoPE; sliding-window or block-sparse top-k) -> +residual
           RMSNorm -> mixture of experts (router + shared expert + SwiGLU experts)  -> +residual
      -> final RMSNorm -> tied LM head -> logits
      -> loss (training) or top-p sampling (generation)              (Sections 7-8)

Same ideas frontier labs use, at toy scale: ~1M parameters instead of ~1T, runs on a laptop CPU.
Only dependency: PyTorch.  Usage:  python mini_frontier.py [--steps 600]
"""

import argparse
import math
import re
import time
from collections import Counter
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================================
# Section 1. Byte-level BPE tokenizer
# =====================================================================================

# Pre-tokenization regex: split text into chunks so merges never cross word boundaries.
# contractions | optional space + letters | optional space + 1-3 digits |
# optional space + punctuation run | trailing whitespace | other whitespace
PRETOKENIZE = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)
EOT = "<|endoftext|>"  # special token separating documents


class BPETokenizer:
    def __init__(self):
        self.merges = {}                                    # (id_a, id_b) -> new_id (rank = order learned)
        self.vocab = {i: bytes([i]) for i in range(256)}    # id -> bytes; starts with all 256 byte values
        self.special = {}                                   # special-token string -> id
        self._cache = {}

    def __len__(self):
        return len(self.vocab) + len(self.special)

    @staticmethod
    def _merge(ids, pair, new_id):
        """Replace every adjacent occurrence of `pair` in `ids` with `new_id`."""
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text, vocab_size):
        """Learn vocab_size - 256 merges: repeatedly merge the most frequent adjacent pair."""
        chunk_counts = Counter(PRETOKENIZE.findall(text))
        # Work on unique chunks weighted by frequency (much faster than the raw corpus).
        words = [[list(c.encode("utf-8")), n] for c, n in chunk_counts.items()]
        for new_id in range(256, vocab_size):
            pair_counts = Counter()
            for ids, n in words:
                for pair in zip(ids, ids[1:]):
                    pair_counts[pair] += n                  # c(a, b)
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.get)   # argmax c(a, b)
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            for w in words:
                w[0] = self._merge(w[0], best, new_id)
        self.special[EOT] = len(self.vocab)
        self._cache.clear()

    def _encode_chunk(self, chunk):
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Merge the adjacent pair with the LOWEST rank (the merge learned earliest).
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, math.inf))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode(self, text):
        ids = []
        parts = text.split(EOT)
        for n, part in enumerate(parts):
            for chunk in PRETOKENIZE.findall(part):
                ids.extend(self._encode_chunk(chunk))
            if n < len(parts) - 1:
                ids.append(self.special[EOT])
        return ids

    def decode(self, ids):
        inv_special = {v: k.encode("utf-8") for k, v in self.special.items()}
        data = b"".join(inv_special.get(i) or self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    @classmethod
    def from_merges(cls, merges, special):
        """Rebuild a trained tokenizer from its merge table (e.g. when loading a checkpoint)."""
        tok = cls()
        for pair, new_id in sorted(merges.items(), key=lambda kv: kv[1]):
            tok.merges[tuple(pair)] = new_id
            tok.vocab[new_id] = tok.vocab[pair[0]] + tok.vocab[pair[1]]
        tok.special = dict(special)
        return tok


# =====================================================================================
# Model configuration
# =====================================================================================

@dataclass
class Config:
    vocab_size: int = 513
    d_model: int = 128              # width of the residual stream (frontier: ~7,000-16,000)
    n_layers: int = 4               # frontier: ~60-120
    n_heads: int = 4                # query heads
    n_kv_heads: int = 2             # grouped-query attention: 2 query heads share each K/V head
    max_seq_len: int = 256
    rope_base: float = 10_000.0
    # Layer pattern: three cheap sliding-window layers, then one block-sparse "selective" layer.
    layer_types: tuple = ("local", "local", "local", "sparse")
    window: int = 32                # sliding-window size (also the local part of sparse layers)
    block_size: int = 16            # KV block size for block-sparse selection
    top_k_blocks: int = 4           # how many past blocks each query may select
    n_experts: int = 8              # routed experts per MoE layer (frontier: 64-384)
    top_k_experts: int = 2          # experts activated per token (frontier: 8 or so)
    n_shared_experts: int = 1       # always-on expert(s)
    d_expert: int = 128             # hidden width of each expert's SwiGLU MLP
    aux_loss_coef: float = 1e-3     # small load-balancing loss
    bias_update_rate: float = 1e-3  # aux-loss-free balancing: router bias step size


# =====================================================================================
# Section 2-3. Normalization and rotary position embeddings (RoPE)
# =====================================================================================

class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * g  - rescales each vector to unit RMS, then a learned gain."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tables(d_head, max_len, base):
    """Precompute cos/sin of m * theta_j for every position m and dimension pair j."""
    two_j = torch.arange(0, d_head, 2).float()
    theta = base ** (-two_j / d_head)            # theta_j = b^(-2j/d)
    m = torch.arange(max_len).float()
    angles = torch.outer(m, theta)               # (max_len, d_head/2)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin, positions=None):
    """Rotate each interleaved pair (x_2j, x_2j+1) of x by angle m * theta_j.  x: (B, H, T, d_head)."""
    T = x.size(-2)
    if positions is None:
        positions = torch.arange(T, device=x.device)
    cos, sin = cos[positions], sin[positions]    # (T, d_head/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    r1 = x1 * cos - x2 * sin                     # [cos -sin] [x1]
    r2 = x1 * sin + x2 * cos                     # [sin  cos] [x2]
    return torch.stack((r1, r2), dim=-1).flatten(-2)


# =====================================================================================
# Section 4. Attention: GQA + RoPE, with sliding-window and block-sparse top-k variants
# =====================================================================================

class Attention(nn.Module):
    def __init__(self, cfg, layer_type):
        super().__init__()
        assert layer_type in ("global", "local", "sparse")
        self.cfg, self.layer_type = cfg, layer_type
        self.h, self.h_kv = cfg.n_heads, cfg.n_kv_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, self.h * self.d_head, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.h_kv * self.d_head, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.h_kv * self.d_head, bias=False)
        self.wo = nn.Linear(self.h * self.d_head, cfg.d_model, bias=False)
        self.density = 1.0  # fraction of causal (query, key) pairs actually attended (for reporting)
        self.trace = False  # when True, record the last token's attention weights for visualization
        self.last_trace = None

    def build_mask(self, q, k):
        """Boolean mask (True = may attend). q, k: (B, H, T, d_head), before RoPE."""
        T = q.size(-2)
        i = torch.arange(T, device=q.device).view(T, 1)   # query positions
        j = torch.arange(T, device=q.device).view(1, T)   # key positions
        causal = j <= i
        if self.layer_type == "global":
            return causal
        local = causal & (i - j < self.cfg.window)          # sliding window
        if self.layer_type == "local":
            return local

        # ---- Block-sparse selection (MiniMax/NSA-style) ----
        bs, nb = self.cfg.block_size, math.ceil(T / self.cfg.block_size)
        B, H, _, D = k.shape
        k_pad = F.pad(k, (0, 0, 0, nb * bs - T))
        k_block = k_pad.view(B, H, nb, bs, D).mean(dim=3)            # one summary key per block
        scores = q @ k_block.transpose(-1, -2) / math.sqrt(D)         # (B, H, T, nb)
        block_end = torch.arange(nb, device=q.device) * bs + bs - 1
        valid = block_end.view(1, nb) <= i                            # only FULLY past blocks (no future leak)
        scores = scores.masked_fill(~valid, float("-inf"))
        top = scores.topk(min(self.cfg.top_k_blocks, nb), dim=-1).indices
        chosen = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, top, True) & valid
        chosen[..., 0] |= valid[..., 0]                               # block 0 = "attention sink"
        token_chosen = chosen.repeat_interleave(bs, dim=-1)[..., :T]  # expand blocks -> tokens
        return (token_chosen | local) & causal

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.d_head).transpose(1, 2)
        k = self.wk(x).view(B, T, self.h_kv, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, T, self.h_kv, self.d_head).transpose(1, 2)
        rep = self.h // self.h_kv                     # GQA: each K/V head serves `rep` query heads
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)

        mask = self.build_mask(q, k)                  # selection uses content, before positions
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # softmax(QK^T/sqrt(d) + mask) V

        with torch.no_grad():
            causal_pairs = T * (T + 1) / 2
            self.density = (mask.float().sum(dim=(-1, -2)).mean() / causal_pairs).item()
            if self.trace:  # explicit softmax for the LAST query only (SDPA doesn't return weights)
                m = mask if mask.dim() == 4 else mask.view(1, 1, T, T)
                m_last = m[:, :, -1:, :].expand(B, self.h, 1, T)
                s = (q[:, :, -1:, :] @ k.transpose(-1, -2)) / math.sqrt(self.d_head)
                w = torch.softmax(s.masked_fill(~m_last, float("-inf")), dim=-1)
                self.last_trace = {"weights": w[0, :, 0, :].cpu(), "allowed": m_last[0, :, 0, :].cpu()}
        return self.wo(out.transpose(1, 2).reshape(B, T, self.h * self.d_head))


# =====================================================================================
# Section 5. Mixture of experts
# =====================================================================================

class SwiGLU(nn.Module):
    """Gated MLP: W_down( SiLU(W_gate x) * (W_up x) )."""

    def __init__(self, d, hidden):
        super().__init__()
        self.w_gate = nn.Linear(d, hidden, bias=False)
        self.w_up = nn.Linear(d, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.experts = nn.ModuleList(SwiGLU(cfg.d_model, cfg.d_expert) for _ in range(cfg.n_experts))
        self.shared = SwiGLU(cfg.d_model, cfg.d_expert * cfg.n_shared_experts)
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        # Aux-loss-free balancing bias: changes WHICH experts are picked, never the gate weights.
        # It is a buffer (not a Parameter): updated by a simple rule, not by gradients.
        self.register_buffer("route_bias", torch.zeros(cfg.n_experts))
        self.register_buffer("load", torch.zeros(cfg.n_experts))
        self.aux_loss = torch.tensor(0.0)
        self.last_choice = None
        self.trace = False
        self.last_trace = None

    def forward(self, x):
        B, T, d = x.shape
        flat = x.reshape(-1, d)                                   # each token is routed independently
        N, E, k = flat.size(0), self.cfg.n_experts, self.cfg.top_k_experts

        affinity = torch.sigmoid(self.router(flat))               # s_e in (0, 1), shape (N, E)
        choice = (affinity + self.route_bias).topk(k, dim=-1).indices
        gates = affinity.gather(-1, choice)
        gates = gates / gates.sum(-1, keepdim=True)               # renormalize over the chosen k

        out = self.shared(flat)                                   # shared expert sees every token
        for e, expert in enumerate(self.experts):
            token_idx, slot = (choice == e).nonzero(as_tuple=True)  # "dispatch"
            if token_idx.numel() == 0:
                continue
            y = expert(flat[token_idx]) * gates[token_idx, slot].unsqueeze(-1)
            out = out.index_add(0, token_idx, y)                  # "combine" (weighted scatter-add)

        counts = torch.bincount(choice.flatten(), minlength=E).float()
        frac_tokens = counts / (N * k)                            # f_e (no gradient)
        mean_prob = (affinity / affinity.sum(-1, keepdim=True)).mean(0)  # P_e (has gradient)
        self.aux_loss = E * (frac_tokens * mean_prob).sum()       # = 1.0 when perfectly balanced
        self.load = counts.detach()
        self.last_choice = choice.detach()
        if self.trace:  # routing decision for the last token
            self.last_trace = {"affinity": affinity[-1].detach().cpu(), "choice": choice[-1].cpu(),
                               "gates": gates[-1].detach().cpu()}
        return out.view(B, T, d)

    @torch.no_grad()
    def update_bias(self):
        """Nudge overloaded experts' bias down and underloaded experts' bias up."""
        self.route_bias += self.cfg.bias_update_rate * torch.sign(self.load.mean() - self.load)


# =====================================================================================
# Section 6. Transformer block and full model
# =====================================================================================

class Block(nn.Module):
    def __init__(self, cfg, layer_type):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(cfg.d_model), Attention(cfg, layer_type)
        self.moe_norm, self.moe = RMSNorm(cfg.d_model), MoE(cfg)
        self.trace = False
        self.last_trace = None

    def forward(self, x, cos, sin):
        a = self.attn(self.attn_norm(x), cos, sin)
        x = x + a                                        # tokens exchange information
        m = self.moe(self.moe_norm(x))
        x = x + m                                        # each token processed by its experts
        if self.trace:  # how much each sublayer wrote into the last token's residual stream
            self.last_trace = {"attn_write": a[0, -1].norm().item(), "moe_write": m[0, -1].norm().item(),
                               "resid": x[0, -1].norm().item()}
        return x


class MiniFrontierLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, t) for t in cfg.layer_types)
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight            # weight tying: E serves as input and output table
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.embed(idx)                                  # (B, T) ids -> (B, T, d) vectors
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.final_norm(x))            # (B, T, vocab)
        if targets is None:
            return logits, None
        ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        aux = sum(b.moe.aux_loss for b in self.blocks) / len(self.blocks)
        return logits, {"ce": ce, "aux": aux, "total": ce + self.cfg.aux_loss_coef * aux}

    def set_trace(self, on):
        for b in self.blocks:
            b.trace = b.attn.trace = b.moe.trace = on

    @torch.no_grad()
    def trace_forward(self, idx):
        """Forward pass that also records what every stage did to the LAST token (batch size 1)."""
        self.set_trace(True)
        try:
            embed_vec = self.embed(idx)[0, -1].cpu()
            logits, _ = self(idx)
        finally:
            self.set_trace(False)
        layers = [{"type": b.attn.layer_type, "attn": b.attn.last_trace, "moe": b.moe.last_trace,
                   "block": b.last_trace, "density": b.attn.density} for b in self.blocks]
        return logits, {"embed": embed_vec, "layers": layers}

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        per_expert = sum(p.numel() for p in self.blocks[0].moe.experts[0].parameters())
        idle = (self.cfg.n_experts - self.cfg.top_k_experts) * per_expert * self.cfg.n_layers
        return total, total - idle

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_p=0.9):
        """Autoregressive sampling: predict, sample one token, append, repeat."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.max_seq_len:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            p_sorted, i_sorted = probs.sort(descending=True)
            p_sorted[p_sorted.cumsum(-1) - p_sorted > top_p] = 0.0   # nucleus (top-p) filter
            p_sorted /= p_sorted.sum(-1, keepdim=True)
            nxt = i_sorted.gather(-1, torch.multinomial(p_sorted, 1))
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# =====================================================================================
# Section 7. Self-checks
# =====================================================================================

def run_checks(tok, cfg):
    print("\n=== Component checks ===")
    s = "Hello, wörld! 123456 tokens\n    indented  émojis 🚗"
    assert tok.decode(tok.encode(s)) == s
    print(f"[ok] tokenizer round-trip (incl. non-ASCII): {len(s)} chars -> {len(tok.encode(s))} tokens")

    cos, sin = rope_tables(32, 512, cfg.rope_base)
    q, k = torch.randn(1, 1, 1, 32), torch.randn(1, 1, 1, 32)
    s1 = (apply_rope(q, cos, sin, torch.tensor([3])) * apply_rope(k, cos, sin, torch.tensor([10]))).sum()
    s2 = (apply_rope(q, cos, sin, torch.tensor([203])) * apply_rope(k, cos, sin, torch.tensor([210]))).sum()
    assert torch.allclose(s1, s2, atol=1e-4)
    print(f"[ok] RoPE score depends only on distance: pos(3,10)={s1:.5f}  pos(203,210)={s2:.5f}")

    torch.manual_seed(1)
    model = MiniFrontierLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 200))
    y = x.clone()
    y[0, 150:] = torch.randint(0, cfg.vocab_size, (50,))
    la, lb = model(x)[0], model(y)[0]
    assert torch.allclose(la[0, :150], lb[0, :150], atol=1e-5)
    print("[ok] causality: changing tokens 150+ leaves logits for positions 0-149 unchanged")

    choice = model.blocks[0].moe.last_choice
    assert all(len(set(row.tolist())) == cfg.top_k_experts for row in choice)
    print(f"[ok] MoE: every token routed to exactly {cfg.top_k_experts} distinct experts")

    model.train()
    _, losses = model(x[:, :-1], x[:, 1:])
    losses["total"].backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    print(f"[ok] gradients reach all parameters (missing: {missing or 'none'})")

    dens = [f"{b.attn.layer_type}={b.attn.density:.2f}" for b in model.blocks]
    print(f"[info] attention density vs full causal at T=200: {', '.join(dens)}")
    total, active = model.param_counts()
    print(f"[info] parameters: {total:,} total, {active:,} active per token ({active / total:.0%})")


# =====================================================================================
# Section 8. Data, training loop, generation
# =====================================================================================

def load_corpus(path=None):
    """Your own .txt file if given; otherwise Python's built-in documentation text (no download)."""
    if path:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    try:
        from pydoc_data.topics import topics          # ~560k chars of English docs shipped with Python
        return EOT.join(topics[k] for k in sorted(topics))
    except ImportError:                                # some Linux distro Pythons strip pydoc_data
        import importlib
        names = ["os", "re", "json", "collections", "itertools", "functools", "pathlib", "typing",
                 "argparse", "logging", "datetime", "decimal", "statistics", "random", "string",
                 "textwrap", "subprocess", "threading", "asyncio", "dataclasses", "inspect", "socket"]
        docs = []
        for n in names:
            mod = importlib.import_module(n)
            docs += [o.__doc__ for o in [mod, *vars(mod).values()] if isinstance(getattr(o, "__doc__", None), str)]
        return EOT.join(dict.fromkeys(docs))


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_batch(data, batch_size, seq_len, device="cpu"):
    starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[s:s + seq_len] for s in starts])
    y = torch.stack([data[s + 1:s + seq_len + 1] for s in starts])   # targets = inputs shifted by one
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, data, batch_size, seq_len, device, n=20):
    model.eval()
    out = sum(model(*get_batch(data, batch_size, seq_len, device))[1]["ce"].item() for _ in range(n)) / n
    model.train()
    return out


def expert_imbalance(model):
    loads = torch.stack([b.moe.load for b in model.blocks])
    return (loads.std(dim=1) / loads.mean(dim=1)).mean().item()   # coefficient of variation


def main():
    ap = argparse.ArgumentParser(description="Train a tiny frontier-style LLM from scratch.")
    ap.add_argument("--steps", type=int, default=600, help="training steps (try 50 for a quick smoke test)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--data", type=str, default=None, help="optional path to your own UTF-8 .txt corpus")
    ap.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--prompt", type=str, default='The "while" statement')
    ap.add_argument("--save", type=str, default=None, help="optional path to save model weights (.pt)")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = pick_device(args.device)
    print(f"PyTorch {torch.__version__} on {device}")

    text = load_corpus(args.data)

    print("=== Tokenizer ===")
    t0 = time.time()
    tok = BPETokenizer()
    tok.train(text[:200_000], vocab_size=512)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"trained 256 merges in {time.time() - t0:.1f}s; vocab = {len(tok)} (256 bytes + 256 merges + 1 special)")
    print(f"corpus: {len(text):,} chars -> {len(data):,} tokens ({len(text) / len(data):.2f} chars/token)")
    print("first merges:", [tok.vocab[i].decode('utf-8', 'replace') for i in range(256, 266)])
    sample = "The assert statement"
    print(f"encode({sample!r}) -> {[tok.decode([i]) for i in tok.encode(sample)]}")

    cfg = Config(vocab_size=len(tok))
    run_checks(tok, cfg)

    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    model = MiniFrontierLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = 50

    def lr_at(step):  # linear warmup, then cosine decay to 10%
        if step < warmup:
            return args.lr * (step + 1) / warmup
        p = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    print(f"\n=== Training: {args.steps} steps, batch {args.batch} x {args.seq} tokens ===")
    print(f"step 0: val loss {evaluate(model, val_data, args.batch, args.seq, device):.3f} "
          f"(uniform guessing = ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.3f})")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(train_data, args.batch, args.seq, device)
        _, losses = model(x, y)
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for b in model.blocks:
            b.moe.update_bias()
        if step % 100 == 0 or step == args.steps:
            print(f"step {step}: train {losses['ce'].item():.3f} | "
                  f"val {evaluate(model, val_data, args.batch, args.seq, device):.3f} | "
                  f"aux {losses['aux'].item():.3f} | expert imbalance {expert_imbalance(model):.2f} | "
                  f"{time.time() - t0:.0f}s")

    print("\n=== Generation ===")
    model.eval()
    prompt_ids = torch.tensor([tok.encode(args.prompt)], device=device)
    out = model.generate(prompt_ids, max_new_tokens=120, temperature=0.8, top_p=0.9)
    print(tok.decode(out[0].tolist()))

    if args.save:
        torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(),
                    "merges": tok.merges, "special": tok.special}, args.save)
        print(f"\nsaved weights + tokenizer to {args.save}")


if __name__ == "__main__":
    main()
