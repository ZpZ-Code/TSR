"""FSSU — minimal feasible-set-state architecture on TimeOmni-1-4B (round 9).

Prompt (unified for every arm, base and strong reminder): chat(user) + "Answer:" with user =
   context (model, constraints, threshold) + "Observations (one line per time point):" + one line per t
   "t=k: a=.., b=.., y=.., eps=.." + "Question: ..." + options + [reminder] + eval2 PROMPT_TAIL.
Arms A / B: one learnable set-state embedding inserted (inputs_embeds) right after the last token of the last observation
   line (after all observations, before the question and the options). Positions 0..T (model's own sequential positions),
   batch 1, no padding -> full causal mask.
   At the output of decoder layers[15] (human L16): h_t = hidden at the last token of observation line t; local interval
   [l_t, u_t] = 2 tanh(sort(MLP([rmsnorm(h_t), a_t/2, b_t, y_t/4, 2 eps_t]))) (shared MLP 2564 -> 128 -> 2).
   A: L = max_t l_t, U = min_t u_t (fixed set intersection; L > U = empty-set state kept).
   B: DeepSets on the same endpoints + mask: rho([mean_t phi(l_t,u_t), max_t phi(l_t,u_t)]) -> 2 tanh -> L, U.
   Both: delta = MLP([L, U, U - L]) (3 -> 128 -> 2560, last layer zero-initialised) is ADDED to the layers[15] output at the
   set-state position; layers[16:32] (L17-32), final norm and the frozen LM head produce the answer. No letter logit is touched.
Arm C: no slot, no module; plain answer-only partial fine-tuning.
Unfrozen original weights (A, B, C): layers[12:16] and layers[20:24] (as round 8). Embedding / LM head frozen.
"""
import torch
import torch.nn as nn

from eval2 import PROMPT_TAIL, REMINDER

LETTER_IDS = [357, 417, 351]
ANSWER_PREFIX = "Answer:"
UNFREEZE = list(range(12, 16)) + list(range(20, 24))
READ = 15
D_MODEL = 2560
OBS_HEAD = "Observations (one line per time point):\n"


def user_text(vis, tau, variant="base"):
    q = f"Question: Is theta at most {tau:.2f} or greater than {tau:.2f}?"
    rem = ("\n\n" + REMINDER) if variant == "reminder" else ""
    return (vis["context"] + "\n\n" + OBS_HEAD + "\n".join(vis["lines"]) + "\n\n" + q + "\nOptions:\n" + "\n".join(vis["options"])
            + rem + "\n\n" + PROMPT_TAIL)


def prompt_text(tok, item, variant="base"):
    msgs = [{"role": "user", "content": user_text(item["visible"], item["tau"], variant)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + ANSWER_PREFIX


def layout(tok, item, variant="base"):
    """token ids + index of the last token of every observation line (actual offsets) + the 4 visible numbers per line"""
    p = prompt_text(tok, item, variant)
    enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
    off, ids = enc.offset_mapping, enc.input_ids
    cur = p.index(OBS_HEAD) + len(OBS_HEAD)
    ends, spill = [], 0
    for ln in item["visible"]["lines"]:
        s = p.index(ln, cur); e = s + len(ln)
        idx = [i for i, (a, b) in enumerate(off) if b > a and a < e and b > s]
        assert idx
        ends.append(idx[-1]); spill += off[idx[-1]][1] > e
        cur = e
    assert ends == sorted(ends) and ends[-1] < len(ids) - 1
    nums = [[item["nums"][k][t] for k in ("a", "b", "y", "eps")] for t in range(item["n"])]
    q = p.index("\n\nQuestion: ")
    assert off[ends[-1]][1] <= q
    return {"ids": ids, "ends": ends, "slot_after": ends[-1], "spill": spill, "nums": nums, "n": len(ids)}


def rmsn(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def slot_init(emb_weight, seed):
    W = emb_weight.float()
    mu = W.mean(0).cpu(); tgt = W.pow(2).mean(1).sqrt().median().cpu()
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(D_MODEL, generator=g)
    s = torch.sqrt(torch.clamp(tgt ** 2 - mu.pow(2).mean(), min=1e-12) / z.pow(2).mean())
    v = mu + s * z
    return v, {"seed": seed, "emb_token_rms_median": float(tgt), "slot_norm": float(v.norm()), "slot_rms": float(v.pow(2).mean().sqrt())}


def feats(nums):
    a, b, y, e = nums.unbind(-1)
    return torch.stack([a / 2, b, y / 4, 2 * e], -1)


class FSSU(nn.Module):
    def __init__(self, arm, emb_weight, seed=42, H_B=32):
        super().__init__()
        assert arm in ("A", "B")
        self.arm = arm
        v, self.init_stats = slot_init(emb_weight, seed)
        self.slot = nn.Parameter(v)
        torch.manual_seed(seed)
        self.local = nn.Sequential(nn.Linear(D_MODEL + 4, 128), nn.GELU(), nn.Linear(128, 2))
        if arm == "B":
            self.phi = nn.Sequential(nn.Linear(2, H_B), nn.GELU(), nn.Linear(H_B, H_B))
            self.rho = nn.Sequential(nn.Linear(2 * H_B, H_B), nn.GELU(), nn.Linear(H_B, 2))
        self.proj = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, D_MODEL))
        nn.init.zeros_(self.proj[-1].weight); nn.init.zeros_(self.proj[-1].bias)

    def local_intervals(self, h, nums):
        o = self.local(torch.cat([rmsn(h.float()), feats(nums)], -1))
        return 2 * torch.tanh(o.min(-1).values), 2 * torch.tanh(o.max(-1).values)

    def aggregate(self, l, u, mask=None):
        """l, u: [n]; mask: [n] bool (True = real line). Returns L, U (scalars)."""
        if mask is None:
            mask = torch.ones_like(l, dtype=torch.bool)
        if self.arm == "A":
            return l.masked_fill(~mask, float("-inf")).max(), u.masked_fill(~mask, float("inf")).min()
        z = self.phi(torch.stack([l, u], -1))
        m = mask.float()[:, None]
        mean = (z * m).sum(0) / m.sum()
        mx = z.masked_fill(~mask[:, None], float("-inf")).max(0).values
        o = 2 * torch.tanh(self.rho(torch.cat([mean, mx], -1)))
        return o[0], o[1]

    def delta(self, L, U):
        return self.proj(torch.stack([L, U, U - L])[None])[0]

    def n_params(self):
        part = lambda m: sum(p.numel() for p in m.parameters())
        out = {"slot": self.slot.numel(), "local_mlp": part(self.local), "inject_mlp": part(self.proj)}
        out["aggregator"] = part(self.phi) + part(self.rho) if self.arm == "B" else 0
        out["total"] = sum(p.numel() for p in self.parameters())
        return out


class Runner:
    """forward with (A/B) or without (C, base) the set path; returns full logits at the last position and the module state"""

    def __init__(self, model, mod=None):
        self.model, self.mod = model, mod
        self.emb = model.model.embed_tokens
        self.ctx, self.cap, self.force_delta = None, {}, None
        model.model.layers[READ].register_forward_hook(self._hook)

    def enable_checkpointing(self):
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.model.layers[READ].gradient_checkpointing = False      # read + inject layer runs outside checkpointing

    def _hook(self, m, inp, out):
        if self.ctx is None:
            return None
        x = out[0] if isinstance(out, tuple) else out
        c = self.ctx
        h = x[0, c["ends"]]
        nums = torch.tensor(c["nums"], dtype=torch.float32, device=x.device)
        l, u = self.mod.local_intervals(h, nums)
        L, U = self.mod.aggregate(l, u)
        d = self.mod.delta(L, U) if self.force_delta is None else self.force_delta
        y = x.clone()
        y[0, c["slot"]] = y[0, c["slot"]] + d.to(x.dtype)
        self.cap.update(l=l, u=u, L=L, U=U, delta_norm=d.detach().float().norm(), slot_hidden_norm=x[0, c["slot"]].detach().float().norm())
        return (y,) + tuple(out[1:]) if isinstance(out, tuple) else y

    def forward(self, lay, path):
        dev = self.emb.weight.device
        E = self.emb(torch.tensor(lay["ids"], device=dev))
        if path:
            k = lay["slot_after"] + 1
            E = torch.cat([E[:k], self.mod.slot.to(E.dtype)[None], E[k:]])
            self.ctx = {"ends": lay["ends"], "slot": k, "nums": lay["nums"]}
        self.cap = {}
        try:
            out = self.model(inputs_embeds=E[None], use_cache=False, logits_to_keep=1)
        finally:
            self.ctx = None
        return out.logits[0, -1].float(), dict(self.cap), E.shape[0]


def trainable_original(model):
    for p in model.parameters():
        p.requires_grad_(False)
    out = []
    for li in UNFREEZE:
        for n, p in model.model.layers[li].named_parameters():
            p.requires_grad_(True); out.append((f"layers.{li}.{n}", p))
    return out


def tensor_sha(tensors):
    import hashlib
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()
