"""NFW — Native Feasibility Workspace on TimeOmni-1-4B (Qwen3.5 hybrid: GatedDeltaNet x3 + full attention x1 per period).

Prompt = chat(base user message, enable_thinking=False) + "Answer:"   (historical common base prompt, eval2.build_messages)
Registers (arms A, B): continuous 2560-d vectors inserted into inputs_embeds (no new token id, vocabulary untouched):
   r_c  (one shared vector) right after the LAST token of EACH of the two substantive candidate texts (visible order),
   r_s  (one vector) right after the last token of the options block (after all options, after both candidates, before
        the prompt tail and the answer position). The original text tokens are all kept; positions are re-indexed 0..T+2
        (sequential, the model's own position computation), batch 1, no padding -> full causal mask.
Read-out: output of decoder layers[23] (human L24) at the two candidate-register positions -> shared LayerNorm+Linear -> 2
   compatibility logits; at the set-register position -> LayerNorm+Linear -> 4 state logits (00, 10, 01, 11; first digit =
   first candidate in visible order). Heads are for the auxiliary losses and diagnostics only; they never enter the answer.
Answer: the model's own layers 25-32, final RMSNorm and (frozen, tied) LM head at the last prompt position.
Arm C: no registers; the same heads read layers[23] output at the two candidate texts' last tokens and at the last prompt
   position.
Trainable original weights (arms A, C): layers[12:16] and layers[20:24] (two complete mixing periods: 3 GatedDeltaNet + 1
   full-attention layer each, incl. their MLPs and norms); FP32 master copies + AdamW (FP32 states); the BF16 working
   weights are overwritten from the masters after every optimizer step. Everything else frozen.
"""
import hashlib

import torch
import torch.nn as nn

from eval2 import build_messages

LETTER_IDS = [357, 417, 351]   # ' A', ' B', ' C'
ANSWER_PREFIX = "Answer:"
CANNOT = "Cannot be determined from the given data"
UNFREEZE = list(range(12, 16)) + list(range(20, 24))
READ = 23
D_MODEL = 2560
STATES = ["00", "10", "01", "11"]


def prompt_text(tok, vis, variant="base"):
    it = {k: vis[k] for k in ("context", "question", "options", "series_text")}
    msgs = build_messages(it, "text", "", variant)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + ANSWER_PREFIX


def layout(tok, vis, variant="base"):
    """token ids + index of the last token of each substantive candidate text (visible order) and of the options block"""
    p = prompt_text(tok, vis, variant)
    enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
    off, ids = enc.offset_mapping, enc.input_ids
    cur = p.index("\nOptions:\n") + len("\nOptions:\n")
    cand_end, spill, letters = [], [], []
    for o in vis["options"]:
        L, t = o.split(". ", 1)
        s0 = p.index(o, cur)
        s, e = s0 + len(L) + 2, s0 + len(o)
        idx = [i for i, (a, b) in enumerate(off) if b > a and a < e and b > s]
        assert idx, "option span"
        k = idx[-1]
        if t != CANNOT:
            cand_end.append(k); spill.append(off[k][1] - e); letters.append(L)
        opt_end, opt_spill = k, off[k][1] - e
        cur = e
    assert len(cand_end) == 2 and cand_end[0] < cand_end[1] <= opt_end < len(ids) - 1
    return {"ids": ids, "cand_end": cand_end, "opt_end": opt_end, "spill": spill, "opt_spill": opt_spill, "letters": letters, "n": len(ids)}


def insert_plan(lay):
    """registers after original token index i; returns sorted insertions and the NEW positions of r_c1, r_c2, r_s"""
    ins = sorted([(lay["cand_end"][0], 0, "c"), (lay["cand_end"][1], 1, "c"), (lay["opt_end"], 2, "s")])
    pos = {}
    for k, (i, order, _) in enumerate(ins):
        pos[order] = i + 1 + k
    return ins, [pos[0], pos[1]], pos[2]


def register_init(emb_weight, seed):
    """vector with the vocabulary-mean direction + Gaussian noise, scaled to the median per-token embedding RMS"""
    W = emb_weight.float()
    mu = W.mean(0).cpu(); rms = W.pow(2).mean(1).sqrt().cpu()
    tgt = rms.median()
    g = torch.Generator().manual_seed(seed)
    out, stats = [], {"emb_mean_rms": float(mu.pow(2).mean().sqrt()), "emb_token_rms_median": float(tgt),
                      "emb_token_norm_median": float(W.norm(dim=1).median().cpu()), "seed": seed}
    for _ in range(2):
        z = torch.randn(D_MODEL, generator=g)
        s = torch.sqrt(torch.clamp(tgt ** 2 - mu.pow(2).mean(), min=1e-12) / z.pow(2).mean())
        out.append(mu + s * z)
    stats.update(reg_c_norm=float(out[0].norm()), reg_s_norm=float(out[1].norm()), reg_c_rms=float(out[0].pow(2).mean().sqrt()),
                 reg_s_rms=float(out[1].pow(2).mean().sqrt()))
    return out, stats


class Workspace(nn.Module):
    """new parameters: registers (A, B) + the two auxiliary heads (A, B, C)"""

    def __init__(self, emb_weight, registers, seed=42):
        super().__init__()
        self.registers = registers
        (rc, rs), self.init_stats = register_init(emb_weight, seed)
        if registers:
            self.reg_c = nn.Parameter(rc.clone()); self.reg_s = nn.Parameter(rs.clone())
        torch.manual_seed(seed)
        self.cand_head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, 1))
        self.set_head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, 4))


class NFW:
    """runs the native model with / without registers and returns (full next-token logits at the last position,
    2 candidate logits, 4 state logits, read positions)"""

    def __init__(self, model, ws):
        self.model, self.ws = model, ws
        self.emb = model.model.embed_tokens
        self.read_pos, self.capture, self.cap = None, False, {}
        self.extra = None          # optional: callable(E) -> E (smoke tests only)
        model.model.layers[READ].register_forward_hook(self._hook)

    def enable_checkpointing(self):
        """activation checkpointing on every decoder layer except the read-out layer (its forward hook must not run
        inside a checkpointed region, otherwise recomputation saves a different number of tensors)"""
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.model.layers[READ].gradient_checkpointing = False

    def _hook(self, mod, inp, out):
        if not self.capture:
            return None            # also skips activation-checkpoint recomputation
        x = out[0] if isinstance(out, tuple) else out
        self.cap["h"] = x[0, self.read_pos]
        return None

    def embeds(self, lay, registers):
        dev = self.emb.weight.device
        E = self.emb(torch.tensor(lay["ids"], device=dev))
        if not registers:
            return E[None], list(lay["cand_end"]) + [lay["n"] - 1]
        ins, cpos, spos = insert_plan(lay)
        pieces, prev = [], 0
        for i, _, kind in ins:
            r = self.ws.reg_c if kind == "c" else self.ws.reg_s
            pieces += [E[prev:i + 1], r.to(E.dtype)[None]]
            prev = i + 1
        pieces.append(E[prev:])
        return torch.cat(pieces)[None], cpos + [spos]

    def forward(self, lay, registers):
        E, read = self.embeds(lay, registers)
        if self.extra is not None:
            E = self.extra(E)
        self.read_pos, self.capture = read, True
        try:
            out = self.model(inputs_embeds=E, use_cache=False, logits_to_keep=1)
        finally:
            self.capture = False
        h = self.cap.pop("h").float()
        cand = self.ws.cand_head(h[:2]).squeeze(-1)
        st = self.ws.set_head(h[2])
        return out.logits[0, -1].float(), cand, st, read, E.shape[1]


def trainable_original(model, arm):
    """(name, bf16 working param) for the unfrozen original weights; all other original weights frozen"""
    for p in model.parameters():
        p.requires_grad_(False)
    out = []
    if arm in ("A", "C"):
        for li in UNFREEZE:
            for n, p in model.model.layers[li].named_parameters():
                p.requires_grad_(True)
                out.append((f"layers.{li}.{n}", p))
    return out


def tensor_sha(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()
