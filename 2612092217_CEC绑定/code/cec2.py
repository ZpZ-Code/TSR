"""CEC v0.2 — semantic-role -> visible-letter binding for the CEC residual interface (round 5).
Reuses round-4 cec.py (Memory, pooling, collate, Injector base). New: role messages (cand1, cand2, cannot),
routing to letters through the VISIBLE option mapping, and the residual delta = R(h) * D^+ C3 r_letter, where
D = C3 W3 diag(1 + w_norm). Then  C3 L_new = R(h)/R(h+delta) * (C3 L_base + C3 r_letter)  (FP32).
Arms: CEC2 (A, B), RoleAdapter (C), Prior (D).
"""
import torch
import torch.nn as nn

from cec import D, HEADS, D_MODEL, Memory, mlp, rmsn, collate as collate_v1, n_params, Injector  # noqa: F401

CANNOT = "Cannot be determined from the given data"
LET = "ABC"
EPS = 1e-6


def visible_perm(options):
    """[letter index of cand1, cand2, cannot] parsed from the visible option strings only"""
    cands, cannot = [], None
    for o in options:
        L, t = o.split(". ", 1)
        if t == CANNOT:
            cannot = LET.index(L)
        else:
            cands.append(LET.index(L))
    assert len(cands) == 2 and cannot is not None, options
    return [cands[0], cands[1], cannot]


def route_matrix(w_norm, W3):
    """D^+ (2560x3, float32) from D = C3 W3 diag(1+w); SVD in float64 on CPU, rank 2"""
    C3 = torch.eye(3, dtype=torch.float64) - 1.0 / 3
    Dm = C3 @ W3.double().cpu() @ torch.diag(1.0 + w_norm.double().cpu())
    U, S, Vh = torch.linalg.svd(Dm, full_matrices=False)
    info = {"singular_values": S.tolist(), "finite": bool(torch.isfinite(Dm).all())}
    Dp = Vh[:2].T @ torch.diag(1.0 / S[:2]) @ U[:, :2].T          # rank-2 pseudo-inverse
    info["DDp_minus_C3_maxabs"] = float((Dm @ Dp - C3).abs().max())
    info["Dp_finite"] = bool(torch.isfinite(Dp).all())
    return Dp.float(), Dm.float(), info


def to_letters(r_role, perm):
    """r_role [B,3] (cand1, cand2, cannot) -> r_letter [B,3] (A,B,C) via perm [B,3]"""
    return torch.zeros_like(r_role).scatter(1, perm, r_role)


def route(r_role, perm, h, Dp):
    r = to_letters(r_role, perm)
    rc = r - r.mean(-1, keepdim=True)
    R = torch.sqrt(h.float().pow(2).mean(-1, keepdim=True) + EPS)
    return R * (rc @ Dp.T.to(rc.dtype)), r


class Routed(nn.Module):
    def __init__(self, Dp):
        super().__init__()
        self.register_buffer("Dp", Dp.clone(), persistent=False)

    def forward(self, b):
        r_role, aux = self.roles(b)
        delta, r_letter = route(r_role, b["perm"], b["h"], self.Dp)
        aux.update(r_role=r_role, r_letter=r_letter)
        return delta, aux


class CEC2(Routed):
    kind = "cec2"

    def __init__(self, Dp):
        super().__init__(Dp)
        self.mem = Memory()
        self.pq = nn.Linear(D_MODEL, D)
        self.pc = nn.Linear(D_MODEL, D)
        self.qry = nn.Linear(2 * D, D)
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.score = mlp(2 * D, D, 1)
        self.joint = mlp(2 * D, D, 1)
        self.rc = mlp(2 * D + 3, 128, 1)
        self.ru = mlp(2 * D + 3, 128, 1)
        for m in (self.rc, self.ru):
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)

    def encode(self, b):
        M = self.mem(b["E"], b["pf"], b["sid"])
        qq = self.pq(rmsn(b["q"]))
        cc = self.pc(rmsn(b["c"]))
        query = self.qry(torch.cat([qq[:, None].expand(-1, 2, -1), cc], -1))
        z, _ = self.attn(query, M, M, key_padding_mask=~b["mask"], need_weights=False)
        return z, query

    def roles(self, b):
        z, query = self.encode(b)
        s = self.score(torch.cat([z, query], -1)).squeeze(-1)
        j = self.joint(torch.cat([z[:, 0] + z[:, 1], (z[:, 0] - z[:, 1]).abs()], -1)).squeeze(-1)
        jl = torch.stack([torch.zeros_like(j), s[:, 0], s[:, 1], s[:, 0] + s[:, 1] + j], -1)
        p = jl.softmax(-1)
        p00, p10, p01, p11 = p[:, 0:1], p[:, 1:2], p[:, 2:3], p[:, 3:4]
        r1 = self.rc(torch.cat([z[:, 0], query[:, 0], p10, p11, p00], -1))
        r2 = self.rc(torch.cat([z[:, 1], query[:, 1], p01, p11, p00], -1))
        ru = self.ru(torch.cat([z[:, 0] + z[:, 1], (z[:, 0] - z[:, 1]).abs(), p00, p10 + p01, p11], -1))
        return torch.cat([r1, r2, ru], -1), {"joint_logits": jl, "p": p, "s": s, "j": j}


class RoleAdapter(Routed):
    """arm C: candidate-conditioned attention, no joint head, same routing"""
    kind = "role_adapter"

    def __init__(self, Dp, H):
        super().__init__(Dp)
        self.mem = Memory()
        self.pq = nn.Linear(D_MODEL, D)
        self.pc = nn.Linear(D_MODEL, D)
        self.qry = nn.Linear(2 * D, D)
        self.attn = nn.MultiheadAttention(D, HEADS, batch_first=True)
        self.rc = mlp(2 * D, H, 1)
        self.ru = mlp(2 * D, H, 1)
        for m in (self.rc, self.ru):
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)

    encode = CEC2.encode

    def roles(self, b):
        z, query = self.encode(b)
        r1 = self.rc(torch.cat([z[:, 0], query[:, 0]], -1))
        r2 = self.rc(torch.cat([z[:, 1], query[:, 1]], -1))
        ru = self.ru(torch.cat([z[:, 0] + z[:, 1], (z[:, 0] - z[:, 1]).abs()], -1))
        return torch.cat([r1, r2, ru], -1), {}


class Prior(Routed):
    """arm D: one learned scalar for the cannot role, no time-series input"""
    kind = "prior"

    def __init__(self, Dp, b=0.0):
        super().__init__(Dp)
        self.b = nn.Parameter(torch.tensor(float(b)))

    def roles(self, b):
        B = b["h"].shape[0]
        z = torch.zeros(B, 1, device=b["h"].device)
        return torch.cat([z, z, z + self.b], -1), {}


def role_adapter_width(target, Dp):
    n1, n2 = n_params(RoleAdapter(Dp, 1)), n_params(RoleAdapter(Dp, 2))
    H = max(1, round((target - n1) / (n2 - n1) + 1))
    H = min((H - 1, H, H + 1), key=lambda k: abs(n1 + (k - 1) * (n2 - n1) - target))
    return H, n_params(RoleAdapter(Dp, H))


def build(arm, Dp, H_C=None, b=0.0, seed=42):
    torch.manual_seed(seed)
    if arm in ("A", "B"):
        return CEC2(Dp)
    if arm == "C":
        return RoleAdapter(Dp, H_C)
    if arm == "D":
        return Prior(Dp, b)
    raise ValueError(arm)


def collate(rows, device="cpu"):
    out = collate_v1(rows, device)
    out["perm"] = torch.tensor([visible_perm(r["options"]) for r in rows], dtype=torch.long, device=device)
    return out


class Injector2(Injector):
    """real-forward injector for routed modules: the module needs h and the visible perm (ctx['perm'])."""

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
             "c": self.ctx["c"][None].to(dev).float(), "h": h[None],
             "perm": torch.tensor([self.ctx["perm"]], dtype=torch.long, device=dev)}
        with torch.no_grad():
            delta, aux = self.module(b)
        self.cap["delta"] = delta[0].detach().float().cpu()
        for k in ("p", "r_role", "r_letter"):
            if k in aux:
                self.cap[k] = aux[k][0].detach().float().cpu()
        x = x.clone()
        x[0, -1] = (h + delta[0].float()).to(x.dtype)
        return (x,) + tuple(args[1:])
