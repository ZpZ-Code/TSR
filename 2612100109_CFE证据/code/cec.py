"""CEC — Candidate-conditioned Evidence Compatibility module (round-4 prototype), plus the shared-adapter control,
the frozen read-out, input construction (spans / pooling) and the real-forward injector for a Qwen3.5-style decoder.

Data flow (one prompt, batch 1, frozen base):
  prompt = chat(base user message) + "Answer:"           next token over {' A',' B',' C'} (single tokens)
  layer-16 output (decoder layers[15])  --pool-->  E  (chunks of 16 series-value tokens, per series)  + pos / series id
                                        --pool-->  q  (mean over context + question tokens)
  frozen input embedding                --mean-->  c1, c2 (the two substantive option texts, letter stripped)
  final-norm input at the last position             h
  module(E, q, c1, c2) -> delta (2560)  ;  logits = lm_head(RMSNorm(h + delta))
Pure torch; no transformers import here (the injector only needs the loaded model object).
"""
import math

import torch
import torch.nn as nn

D_MODEL, D, HEADS, CHUNK, N_SID, N_PF = 2560, 128, 4, 16, 4, 17
LETTERS = ["A", "B", "C"]
LETTER_IDS = [357, 417, 351]  # ' A', ' B', ' C' in the Qwen3.5 / TimeOmni tokenizer (checked per prompt)
ANSWER_PREFIX = "Answer:"
DATA_HEAD = "Data (comma-separated values in time order; NaN = missing):\n"
STATES = ["00", "10", "01", "11"]


def rmsn(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rmsnorm_frozen(x, w, eps=1e-6):
    """Qwen3_5RMSNorm in float32: x * rsqrt(mean(x^2)+eps) * (1 + w)"""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


def pos_feats(r, size):
    """r: relative position in (0,1) [S]; size: chunk length [S] -> [S, 17]"""
    k = (2.0 ** torch.arange(8, dtype=torch.float32)) * math.pi
    a = r.float()[:, None] * k[None]
    return torch.cat([torch.sin(a), torch.cos(a), (size.float() / CHUNK)[:, None]], -1)


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe = nn.Linear(D_MODEL, D)
        self.pos = nn.Linear(N_PF, D)
        self.sid = nn.Embedding(N_SID, D)

    def forward(self, E, pf, sid):
        return self.pe(rmsn(E)) + self.pos(pf) + self.sid(sid)


class CEC(nn.Module):
    """Arms A and B (identical architecture; they differ only in the loss)."""
    kind = "cec"

    def __init__(self, out_hidden=256):
        super().__init__()
        self.mem = Memory()
        self.pq = nn.Linear(D_MODEL, D)
        self.pc = nn.Linear(D_MODEL, D)
        self.qry = nn.Linear(2 * D, D)
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.score = mlp(2 * D, D, 1)
        self.joint = mlp(2 * D, D, 1)
        self.out = mlp(2 * D + 3, out_hidden, D_MODEL)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, b):
        M = self.mem(b["E"], b["pf"], b["sid"])
        qq = self.pq(rmsn(b["q"]))                                   # [B,D]
        cc = self.pc(rmsn(b["c"]))                                   # [B,2,D]
        query = self.qry(torch.cat([qq[:, None].expand(-1, 2, -1), cc], -1))  # [B,2,D]
        z, _ = self.attn(query, M, M, key_padding_mask=~b["mask"], need_weights=False)  # [B,2,D]
        s = self.score(torch.cat([z, query], -1)).squeeze(-1)       # [B,2]
        j = self.joint(torch.cat([z[:, 0] + z[:, 1], (z[:, 0] - z[:, 1]).abs()], -1)).squeeze(-1)  # [B]
        jl = torch.stack([torch.zeros_like(j), s[:, 0], s[:, 1], s[:, 0] + s[:, 1] + j], -1)  # (00,10,01,11)
        p = jl.softmax(-1)
        m = torch.cat([p[:, 1:2] * z[:, 0] + p[:, 2:3] * z[:, 1], p[:, 3:4] * (z[:, 0] + z[:, 1]),
                       p[:, 0:1], p[:, 1:2] + p[:, 2:3], p[:, 3:4]], -1)  # [B, 2D+3]
        return self.out(m), {"joint_logits": jl, "p": p, "s": s, "j": j, "m": m}


class SharedAdapter(nn.Module):
    """Arm C: same inputs / memory / attention, one candidate-agnostic query, ordinary residual MLP."""
    kind = "adapter"

    def __init__(self, out_hidden):
        super().__init__()
        self.mem = Memory()
        self.pq = nn.Linear(D_MODEL, D)
        self.pc = nn.Linear(D_MODEL, D)
        self.qry = nn.Linear(2 * D, D)
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.out = mlp(2 * D, out_hidden, D_MODEL)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, b):
        M = self.mem(b["E"], b["pf"], b["sid"])
        qq = self.pq(rmsn(b["q"]))
        cbar = self.pc(rmsn((b["c"][:, 0] + b["c"][:, 1]) / 2))
        query = self.qry(torch.cat([qq, cbar], -1))[:, None]        # [B,1,D]
        z, _ = self.attn(query, M, M, key_padding_mask=~b["mask"], need_weights=False)
        return self.out(torch.cat([z[:, 0], query[:, 0]], -1)), {}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def adapter_width_matching(target):
    """H_C minimising |params_C - target|"""
    best = None
    for H in range(16, 2048):
        torch.manual_seed(0)
        n = n_params(SharedAdapter(H))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (H, n)
    return best


def build(kind, out_hidden=None, seed=42):
    torch.manual_seed(seed)
    if kind in ("A", "B"):
        return CEC()
    return SharedAdapter(out_hidden)


def letter_logits(h, delta, w, W3):
    return rmsnorm_frozen(h + delta, w) @ W3.T


# ----------------------------------------------------------------------------------------------- input construction
def spans(prompt, item):
    """char spans: per-series value strings, context, question (all must be found)."""
    u = prompt.index("<|im_start|>user\n")
    ctx0 = prompt.index(item["context"], u)
    dh = prompt.index(DATA_HEAD, ctx0)
    cur = dh + len(DATA_HEAD)
    ser = []
    for k, v in item["series_text"].items():
        line = f"{k}: {v}"
        p = prompt.index(line, cur)
        ser.append((p + len(k) + 2, p + len(line)))
        cur = p + len(line)
    qtag = "\n\nQuestion: " + item["question"]
    qp = prompt.index(qtag, cur) + len("\n\nQuestion: ")
    return {"series": ser, "context": (ctx0, ctx0 + len(item["context"])), "question": (qp, qp + len(item["question"]))}


def token_index(offsets, span):
    s, e = span
    return [i for i, (a, b) in enumerate(offsets) if b > a and a < e and b > s]


def plan(tok, prompt, item):
    """token ids + indices of series-value tokens (per series) and of context+question tokens"""
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    sp = spans(prompt, item)
    ser = [token_index(enc.offset_mapping, s) for s in sp["series"]]
    qi = sorted(set(token_index(enc.offset_mapping, sp["context"]) + token_index(enc.offset_mapping, sp["question"])))
    flat = [i for s in ser for i in s]
    assert len(flat) == len(set(flat)) and all(len(s) > 0 for s in ser) and not (set(flat) & set(qi)), "span overlap"
    chunks = []  # (series id, token idx list, rel pos)
    for sid, idx in enumerate(ser):
        n = len(idx)
        for st in range(0, n, CHUNK):
            sub = idx[st:st + CHUNK]
            centre = st + (len(sub) - 1) / 2
            chunks.append((sid, sub, (centre + 0.5) / n))
    return enc.input_ids, chunks, qi


def pool(x, chunks, qi):
    """x: layer-16 output [T, 2560] (any float dtype) -> E [S,2560] f32, pf [S,17], sid [S], q [2560] f32"""
    xf = x.float()
    E = torch.stack([xf[idx].mean(0) for _, idx, _ in chunks])
    sid = torch.tensor([s for s, _, _ in chunks], dtype=torch.long)
    r = torch.tensor([r for _, _, r in chunks], dtype=torch.float32)
    size = torch.tensor([len(idx) for _, idx, _ in chunks], dtype=torch.float32)
    q = xf[qi].mean(0)
    return E, pos_feats(r, size), sid, q


def candidate_texts(item):
    """the two substantive option texts in display order, letter prefix stripped (visible text only)"""
    from prompts import CANNOT
    out = []
    for o in item["options"]:
        L, t = o.split(". ", 1)
        if t != CANNOT:
            out.append((L, t))
    assert len(out) == 2
    return out


def collate(rows, device="cpu"):
    """rows: list of dicts with E [S,2560], pf [S,17], sid [S], q [2560], c [2,2560], h [2560]"""
    B, S = len(rows), max(r["E"].shape[0] for r in rows)
    E = torch.zeros(B, S, D_MODEL)
    pf = torch.zeros(B, S, N_PF)
    sid = torch.zeros(B, S, dtype=torch.long)
    mask = torch.zeros(B, S, dtype=torch.bool)
    for k, r in enumerate(rows):
        n = r["E"].shape[0]
        E[k, :n], pf[k, :n], sid[k, :n], mask[k, :n] = r["E"].float(), r["pf"], r["sid"], True
    out = {"E": E, "pf": pf, "sid": sid, "mask": mask, "q": torch.stack([r["q"].float() for r in rows]),
           "c": torch.stack([r["c"].float() for r in rows]), "h": torch.stack([r["h"].float() for r in rows])}
    return {k: v.to(device) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------- real-forward injector
class Injector:
    """Registers two hooks on a loaded Qwen3_5ForCausalLM:
       layers[15] forward hook  : pools E / q from the layer output (prefill pass only; nothing else stored)
       model.norm pre-hook      : records h at the last position and, if a module is attached, replaces it by h + delta
    With ctx=None (no time-series candidate interface) both hooks return None -> the original forward path."""

    def __init__(self, model, module=None):
        self.model, self.bb, self.module = model, model.model, module
        self.ctx, self.cap = None, {}
        self.handles = [self.bb.layers[15].register_forward_hook(self._l16),
                        self.bb.norm.register_forward_pre_hook(self._norm)]

    def _l16(self, mod, inp, out):
        if self.ctx is None:
            return None
        x = out[0] if isinstance(out, tuple) else out
        if x.shape[1] != self.ctx["n_tokens"]:  # decode steps during generation: not applicable
            return None
        E, pf, sid, q = pool(x[0], self.ctx["chunks"], self.ctx["qi"])
        self.cap.update(E=E, pf=pf, sid=sid, q=q)
        return None

    def _norm(self, mod, args):
        if self.ctx is None:
            return None
        x = args[0]
        if x.shape[1] != self.ctx["n_tokens"]:
            return None
        h = x[0, -1].float()
        self.cap["h"] = h.clone()
        if self.module is None:
            return None
        dev = h.device
        b = {"E": self.cap["E"][None].to(dev), "pf": self.cap["pf"][None].to(dev), "sid": self.cap["sid"][None].to(dev),
             "mask": torch.ones(1, self.cap["E"].shape[0], dtype=torch.bool, device=dev), "q": self.cap["q"][None].to(dev),
             "c": self.ctx["c"][None].to(dev).float()}
        with torch.no_grad():
            delta, aux = self.module(b)
        self.cap["delta"] = delta[0].detach().float().cpu()
        self.cap["p"] = aux["p"][0].detach().float().cpu() if "p" in aux else None
        x = x.clone()
        x[0, -1] = (h + delta[0].float()).to(x.dtype)
        return (x,) + tuple(args[1:])

    def remove(self):
        for hd in self.handles:
            hd.remove()
        self.handles = []


def make_ctx(tok, model, item, prompt):
    ids, chunks, qi = plan(tok, prompt, item)
    emb = model.model.embed_tokens.weight
    c = torch.stack([emb[tok(t, add_special_tokens=False).input_ids].float().mean(0).cpu() for _, t in candidate_texts(item)])
    return torch.tensor([ids]), {"n_tokens": len(ids), "chunks": chunks, "qi": qi, "c": c}
