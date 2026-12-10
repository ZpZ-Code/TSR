"""NCE-A — Numeric-Constraint Evidence interaction, minimal prototype (round 6).

Real forward data flow (one prompt, batch 1, frozen TimeOmni-1-4B, bf16):
  prompt = chat(base user message incl. the ORIGINAL numeric text) + "Answer:"
  layers[0..27] (frozen, no autograd graph: nothing upstream requires grad)
     ├─ layers[15] output  --(arm B only, no grad)-->  L16 chunks of 16 value tokens (round-4 pooling)
     └─ layers[27] output X (= "L28", [T,2560]):
          q   = mean X over context + question tokens        c_i = X at the LAST token of visible candidate text i
          memory M  (A, C: numeric patches parsed from the visible series_text;  B: L16 chunks)  + null token
          query_i = Lin([P_q rmsn(q), P_c rmsn(c_i)]);   slots: query_i + e_+, query_i + e_-  -> shared cross-attn on M
          z_i = [z_i+, z_i-]
          A/B: s_i = MLP_s([z_i, query_i]), j = MLP_j([z1+z2, |z1-z2|]), p = softmax(0, s1, s2, s1+s2+j)
               v_i   = MLP_c([z_i, query_i, p_only_i, p11, p00])            (2560, last layer zero-init)
               v_und = MLP_u([z1+z2, |z1-z2|, p00, p10+p01, p11])           (2560, last layer zero-init)
          C:   v_i = MLP_c([z_i, query_i]),  v_und = MLP_u([z1+z2, |z1-z2|])     (no joint state)
          bounded message  m = 0.1 * ||X[pos]|| * v / (1 + ||v||)
          X[end token of cand1] += m_1 ; X[end of cand2] += m_2 ; X[end of 'Cannot be determined' option] += m_und
  layers[28..31] (frozen weights, autograd graph kept) -> final RMSNorm -> lm_head at the last position only
The last prompt position itself is never written: any change of the answer logits travels through layers 28-31.
Visible-only inputs: options text / order, series_text (values, NaN, series names via order), context, question.
"""
import math

import numpy as np
import torch
import torch.nn as nn

from cec import CHUNK, D_MODEL, mlp, pos_feats, rmsn, spans, token_index  # noqa: F401

D, HEADS, PATCH, N_SID, N_PF, NFEAT = 128, 4, 8, 4, 17, 7
CANNOT = "Cannot be determined from the given data"
LET = "ABC"
BOUND = 0.10
L_READ, L16_IDX = 27, 15


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


# ----------------------------------------------------------------------------------------- numeric patches (A, C)
def numeric_patches(series_text, masked=False):
    """visible series_text -> patch features [P, 64], pos feats [P, 17], sid [P]; masked=True -> no patches (null only)"""
    feats, pfs, sids = [], [], []
    for sid, (name, v) in enumerate(series_text.items()):
        toks = [t.strip() for t in v.split(",")]
        x = np.array([np.nan if t == "NaN" else float(t) for t in toks], dtype=np.float64)
        L = len(x)
        m = np.isfinite(x)
        mu = float(x[m].mean()) if m.any() else 0.0
        sd = float(x[m].std()) if m.any() else 0.0
        f = np.zeros((L, NFEAT))
        f[m, 0] = slog(x[m])
        f[m, 1] = np.clip((x[m] - mu) / (sd + 1e-6), -20, 20)
        prev = None
        for t in range(L):
            if m[t]:
                if prev is not None:
                    f[t, 2] = slog(x[t] - prev); f[t, 4] = 1.0
                prev = x[t]
        f[:, 3] = m.astype(float)
        f[:, 5], f[:, 6] = slog(mu), slog(sd)
        for st in range(0, L, PATCH):
            blk = f[st:st + PATCH]
            n = len(blk)
            pad = np.zeros((PATCH, NFEAT)); pad[:n] = blk
            exist = np.zeros(PATCH); exist[:n] = 1.0
            feats.append(np.concatenate([pad.reshape(-1), exist]))
            centre = st + (n - 1) / 2
            pfs.append(((centre + 0.5) / L, n))
            sids.append(sid)
    feats = torch.tensor(np.array(feats), dtype=torch.float32)
    r = torch.tensor([a for a, _ in pfs], dtype=torch.float32)
    size = torch.tensor([b for _, b in pfs], dtype=torch.float32) * (CHUNK / PATCH)  # pos_feats divides by CHUNK
    out = {"X": feats, "pf": pos_feats(r, size), "sid": torch.tensor(sids, dtype=torch.long)}
    out["keep"] = torch.zeros(len(sids), dtype=torch.bool) if masked else torch.ones(len(sids), dtype=torch.bool)
    if masked:
        out["X"] = torch.zeros_like(out["X"])
    return out


# ----------------------------------------------------------------------------------------- prompt plan
def option_end_tokens(prompt, item, offsets):
    """token index of the LAST token of each visible option TEXT; returns (cand1, cand2, cannot) and perm letters"""
    oh = prompt.index("\nOptions:\n")
    cur = oh
    ends, roles = {}, []
    cands = []
    for o in item["options"]:
        L, t = o.split(". ", 1)
        p = prompt.index(o, cur)
        s, e = p + len(L) + 2, p + len(o)
        idx = token_index(offsets, (s, e))
        assert idx and offsets[idx[-1]][1] >= e - 1, "option span"
        cur = p + len(o)
        if t == CANNOT:
            ends["cannot"] = (idx[-1], LET.index(L))
        else:
            cands.append((idx[-1], LET.index(L)))
    assert len(cands) == 2 and "cannot" in ends
    pos = [cands[0][0], cands[1][0], ends["cannot"][0]]
    perm = [cands[0][1], cands[1][1], ends["cannot"][1]]
    return pos, perm


def plan(tok, prompt, item):
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    off = enc.offset_mapping
    sp = spans(prompt, item)
    ser = [token_index(off, s) for s in sp["series"]]
    qi = sorted(set(token_index(off, sp["context"]) + token_index(off, sp["question"])))
    chunks = []
    for sid, idx in enumerate(ser):
        n = len(idx)
        for st in range(0, n, CHUNK):
            sub = idx[st:st + CHUNK]
            chunks.append((sid, sub, (st + (len(sub) - 1) / 2 + 0.5) / n))
    pos, perm = option_end_tokens(prompt, item, off)
    assert max(pos) < len(enc.input_ids) - 1
    return {"ids": torch.tensor([enc.input_ids]), "n_tokens": len(enc.input_ids), "qi": qi, "chunks": chunks, "pos": pos, "perm": perm}


def pool16(x, chunks):
    xf = x.float()
    E = torch.stack([xf[idx].mean(0) for _, idx, _ in chunks])
    r = torch.tensor([r for _, _, r in chunks], dtype=torch.float32)
    size = torch.tensor([len(idx) for _, idx, _ in chunks], dtype=torch.float32)
    return {"X": E, "pf": pos_feats(r, size), "sid": torch.tensor([s for s, _, _ in chunks], dtype=torch.long),
            "keep": torch.ones(len(chunks), dtype=torch.bool)}


# ----------------------------------------------------------------------------------------- modules
class MemoryEncoder(nn.Module):
    def __init__(self, source, W_in=None):
        super().__init__()
        self.source = source
        if source == "numeric":
            self.inp = mlp(PATCH * NFEAT + PATCH, W_in, D)
        else:  # "l16"
            self.inp = nn.Linear(D_MODEL, D)
        self.pos = nn.Linear(N_PF, D)
        self.sid = nn.Embedding(N_SID, D)
        self.null = nn.Parameter(torch.zeros(D))
        nn.init.normal_(self.null, std=0.02)
        layer = nn.TransformerEncoderLayer(D, HEADS, dim_feedforward=2 * D, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, mem):
        X = mem["X"] if self.source == "numeric" else rmsn(mem["X"])
        tokens = self.inp(X) + self.pos(mem["pf"]) + self.sid(mem["sid"])
        tokens = torch.cat([self.null[None], tokens], 0)[None]                          # [1, 1+P, D]
        keep = torch.cat([torch.ones(1, dtype=torch.bool, device=tokens.device), mem["keep"]])[None]
        return self.enc(tokens, src_key_padding_mask=~keep), keep


class NCE(nn.Module):
    """arm A (source='numeric') and arm B (source='l16'); joint=False -> arm C (numeric, no joint state)"""

    def __init__(self, source, joint=True, W_in=256, H_msg=128):
        super().__init__()
        self.joint_on = joint
        self.mem = MemoryEncoder(source, W_in)
        self.pq = nn.Linear(D_MODEL, D)
        self.pc = nn.Linear(D_MODEL, D)
        self.qry = nn.Linear(2 * D, D)
        self.slots = nn.Parameter(torch.randn(2, D) * 0.02)
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        if joint:
            self.score = mlp(3 * D, D, 1)
            self.jnt = mlp(4 * D, D, 1)
            self.mc = mlp(3 * D + 3, H_msg, D_MODEL)
            self.mu = mlp(4 * D + 3, H_msg, D_MODEL)
        else:
            self.mc = mlp(3 * D, H_msg, D_MODEL)
            self.mu = mlp(4 * D, H_msg, D_MODEL)
        for m in (self.mc, self.mu):
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)

    def forward(self, mem, q, c):
        """mem: dict (unbatched); q [2560]; c [2,2560] (L28 reads, detached) -> raw messages v [3,2560] (cand1,cand2,und), aux"""
        M, keep = self.mem(mem)
        query = self.qry(torch.cat([self.pq(rmsn(q))[None].expand(2, -1), self.pc(rmsn(c))], -1))   # [2, D]
        Q = (query[:, None, :] + self.slots[None]).reshape(1, 4, D)                               # (c1+,c1-,c2+,c2-)
        z, _ = self.attn(Q, M, M, key_padding_mask=~keep, need_weights=False)
        z = z.reshape(2, 2 * D)                                                                   # z_i = [z_i+, z_i-]
        agg = torch.cat([z[0] + z[1], (z[0] - z[1]).abs()])
        aux = {}
        if self.joint_on:
            s = self.score(torch.cat([z, query], -1)).squeeze(-1)                                 # [2]
            j = self.jnt(agg).squeeze(-1)
            jl = torch.stack([torch.zeros_like(j), s[0], s[1], s[0] + s[1] + j])
            p = jl.softmax(-1)
            p00, p10, p01, p11 = p[0:1], p[1:2], p[2:3], p[3:4]
            v1 = self.mc(torch.cat([z[0], query[0], p10, p11, p00]))
            v2 = self.mc(torch.cat([z[1], query[1], p01, p11, p00]))
            vu = self.mu(torch.cat([agg, p00, p10 + p01, p11]))
            aux.update(joint_logits=jl, p=p)
        else:
            v1 = self.mc(torch.cat([z[0], query[0]]))
            v2 = self.mc(torch.cat([z[1], query[1]]))
            vu = self.mu(agg)
        return torch.stack([v1, v2, vu]), aux


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def build(arm, W_in, H_C, seed=42):
    torch.manual_seed(seed)
    if arm == "A":
        return NCE("numeric", True, W_in=W_in)
    if arm == "B":
        return NCE("l16", True)
    if arm == "C":
        return NCE("numeric", False, W_in=W_in, H_msg=H_C)
    raise ValueError(arm)


def match_widths():
    """W_in (A's patch MLP width) minimising |A - B|; then H_C minimising |C - A|. Both affine in the width."""
    nB = n_params(NCE("l16", True))
    a1, a2 = n_params(NCE("numeric", True, W_in=1)), n_params(NCE("numeric", True, W_in=2))
    W = max(1, round((nB - a1) / (a2 - a1) + 1))
    W = min((W - 1, W, W + 1), key=lambda k: abs(a1 + (k - 1) * (a2 - a1) - nB))
    nA = n_params(NCE("numeric", True, W_in=W))
    c1, c2 = n_params(NCE("numeric", False, W_in=W, H_msg=1)), n_params(NCE("numeric", False, W_in=W, H_msg=2))
    H = max(1, round((nA - c1) / (c2 - c1) + 1))
    H = min((H - 1, H, H + 1), key=lambda k: abs(c1 + (k - 1) * (c2 - c1) - nA))
    nC = n_params(NCE("numeric", False, W_in=W, H_msg=H))
    return {"W_in": W, "H_C": H, "A": nA, "B": nB, "C": nC, "A_vs_B": (nA - nB) / nB, "C_vs_A": (nC - nA) / nA}


# ----------------------------------------------------------------------------------------- real-forward injector
class Injector28:
    """layers[15] hook (arm B memory, no grad) + layers[27] output hook (read q / c, write bounded messages).
    ctx None -> both hooks return None (original path)."""

    def __init__(self, model):
        self.model, self.bb = model, model.model
        self.module, self.ctx, self.cap = None, None, {}
        self.handles = [self.bb.layers[L16_IDX].register_forward_hook(self._l16),
                        self.bb.layers[L_READ].register_forward_hook(self._l28)]

    def _l16(self, mod, inp, out):
        if self.ctx is None or self.module is None or self.module.mem.source != "l16":
            return None
        x = out[0] if isinstance(out, tuple) else out
        with torch.no_grad():
            self.cap["mem16"] = pool16(x[0].detach(), self.ctx["chunks"])
        return None

    def _l28(self, mod, inp, out):
        if self.ctx is None:
            return None
        x = out[0] if isinstance(out, tuple) else out
        X = x[0]
        q = X[self.ctx["qi"]].detach().float().mean(0)
        c = X[self.ctx["pos"][:2]].detach().float()
        self.cap["l28_last_in"] = X[-1].detach().float().clone()
        if self.module is None:
            return None
        dev = X.device
        if self.module.mem.source == "l16":
            mem = {k: v.to(dev) for k, v in self.cap["mem16"].items()}
        else:
            mem = {k: v.to(dev) for k, v in self.ctx["numeric"].items()}
        v, aux = self.module(mem, q, c)
        pos = self.ctx["pos"]
        rn = X[pos].detach().float().norm(dim=-1, keepdim=True)                  # residual norms at the 3 positions
        vn = v.norm(dim=-1, keepdim=True)
        msg = BOUND * rn * v / (1.0 + vn)
        self.cap.update(aux=aux, msg_norm=msg.detach().norm(dim=-1).cpu(), res_norm=rn.squeeze(-1).cpu(),
                        sat=(vn / (1 + vn)).detach().squeeze(-1).cpu())
        pt = torch.tensor(pos, device=dev)
        Xn = X.clone()
        Xn[pt] = (X[pt].float() + msg).to(X.dtype)                             # exact no-op when msg == 0
        Xn = Xn[None]
        return (Xn,) + tuple(out[1:]) if isinstance(out, tuple) else Xn

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def enable_upper_checkpoint(model, start=28):
    """activation checkpointing of the frozen upper decoder blocks (only active when autograd is on)"""
    import torch.utils.checkpoint as ckp
    for L in model.model.layers[start:]:
        orig = L.forward

        def f(*args, _orig=orig, **kw):
            if torch.is_grad_enabled():
                return ckp.checkpoint(_orig, *args, use_reentrant=False, **kw)
            return _orig(*args, **kw)
        L.forward = f
