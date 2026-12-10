"""CFE: candidate-conditioned constraint-evidence module (round 7). Trainable on cached L16 states; the LLM stays frozen.

Inputs per candidate i of an item (all cached, see cache7.py):
  value memory  : per original value string, L16 overlap-weighted state h_v [2560] + visible features f_v [16] + series id
  constraints   : L16 states of the context/series-name/question tokens of the value-free text prompt  u_k [2560]
  candidate     : L16 states of the candidate tokens of the same prompt                                [2560]
Arms
  A  CFE: each constraint token u_k is projected and the shared candidate condition c_i (mean of projected candidate tokens)
     is added: q_ik = LN(P_q u_k + c_i). Every q_ik cross-attends (shared 4-head attention, d = 128) over the value memory ->
     slot e_ik. A shared MLP reads [e_ik, q_ik, e_ik * q_ik] -> g_ik; z_i = [mean_k g_ik, max_k g_ik] (fixed). A shared scalar
     head gives s_i: p_i = sigmoid(s_i) (consistency), tanh(s_i) (dimensionless margin prediction).
  B  = A architecture (loss differs: BCE only)
  C  plain readout: one query q_i = LN(mean_k P_q u_k + c_i); one shared cross-attention -> e_i; MLP([e_i, q_i, e_i * q_i]) -> s_i
     (MLP width chosen once so that the parameter count is within +-10 % of A)
  D  = A but the memory is ONLY the learnable null token (no value input at all)
Both candidates use the same module; candidate i's score never reads candidate j (no cross-candidate path).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

D, HEADS, D_LLM, NF, NSID = 128, 4, 2560, 16, 4


def rmsn(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class Memory(nn.Module):
    def __init__(self, null_only=False):
        super().__init__()
        self.null_only = null_only
        self.ph, self.pf, self.sid = nn.Linear(D_LLM, D), nn.Linear(NF, D), nn.Embedding(NSID, D)
        self.ln = nn.LayerNorm(D)
        self.null = nn.Parameter(torch.randn(D) * 0.02)

    def forward(self, V, VF, VS, vmask):
        """V [B,N,2560], VF [B,N,16], VS [B,N], vmask [B,N] (True = real value) -> M [B,1+N,D], keep [B,1+N]"""
        B = V.shape[0]
        null = self.null.expand(B, 1, D)
        one = torch.ones(B, 1, dtype=torch.bool, device=V.device)
        if self.null_only:
            return null, one
        m = self.ln(self.ph(rmsn(V)) + self.pf(VF) + self.sid(VS))
        m = m * vmask[..., None]                      # padded slots are zero and masked out of attention
        return torch.cat([null, m], 1), torch.cat([one, vmask], 1)


class Query(nn.Module):
    def __init__(self):
        super().__init__()
        self.pq, self.pc = nn.Linear(D_LLM, D), nn.Linear(D_LLM, D)
        self.ln = nn.LayerNorm(D)

    def tokens(self, QT, qmask):
        return self.pq(rmsn(QT)) * qmask[..., None]

    def cand(self, CT, cmask):
        c = self.pc(rmsn(CT)) * cmask[..., None]
        return c.sum(1) / cmask.sum(1, keepdim=True).clamp(min=1)


class CFE(nn.Module):
    def __init__(self, null_memory=False):
        super().__init__()
        self.mem, self.qry = Memory(null_memory), Query()
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.slot = mlp(3 * D, 2 * D, D)
        self.head = mlp(2 * D, D, 1)

    def forward(self, b):
        M, keep = self.mem(b["V"], b["VF"], b["VS"], b["vmask"])
        u = self.qry.tokens(b["QT"], b["qmask"])
        c = self.qry.cand(b["CT"], b["cmask"])
        q = self.qry.ln(u + c[:, None])                                           # [B,Nq,D]
        e, _ = self.attn(q, M, M, key_padding_mask=~keep, need_weights=False)
        g = self.slot(torch.cat([e, q, e * q], -1))
        qm = b["qmask"][..., None]
        mean = (g * qm).sum(1) / qm.sum(1).clamp(min=1)
        mx = g.masked_fill(~qm, float("-inf")).max(1).values
        z = torch.cat([mean, mx], -1)
        return self.head(z).squeeze(-1), z


class Readout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mem, self.qry = Memory(False), Query()
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.out = nn.Sequential(nn.Linear(3 * D, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, b):
        M, keep = self.mem(b["V"], b["VF"], b["VS"], b["vmask"])
        u = self.qry.tokens(b["QT"], b["qmask"])
        qbar = u.sum(1) / b["qmask"].sum(1, keepdim=True).clamp(min=1)
        q = self.qry.ln(qbar + self.qry.cand(b["CT"], b["cmask"]))[:, None]
        e, _ = self.attn(q, M, M, key_padding_mask=~keep, need_weights=False)
        z = torch.cat([e, q, e * q], -1)[:, 0]
        return self.out(z).squeeze(-1), z


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def readout_width():
    a = n_params(CFE())
    best = min(range(64, 1024), key=lambda w: abs(n_params(Readout(w)) - a))
    return best


def build(arm, seed, width_c=None):
    torch.manual_seed(seed)
    if arm in ("A", "B"):
        return CFE(False)
    if arm == "D":
        return CFE(True)
    if arm == "C":
        return Readout(width_c or readout_width())
    raise ValueError(arm)


def loss_fn(arm, s, y, tgt, valid):
    """BCE averaged over candidates (= per item mean of its two candidates, then over items);
    + 0.5 * Huber(tanh(s), target, delta 0.2) over valid margins (0 if none) for A, C, D."""
    bce = F.binary_cross_entropy_with_logits(s, y)
    if arm == "B" or valid.sum() == 0:
        hub = torch.zeros((), device=s.device)
    else:
        hub = F.huber_loss(torch.tanh(s[valid]), tgt[valid], delta=0.2)
    return bce + (0.0 if arm == "B" else 0.5) * hub, bce, hub
