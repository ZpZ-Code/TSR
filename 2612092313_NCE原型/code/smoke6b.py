"""Smoke part 2: upper-block activation checkpointing (numerics, gradients, memory, speed) + answer reachability of the
bounded option-token messages through layers 28-31 (free message vectors optimised on single items; unit test only).
python smoke6b.py --model M --enew .. --e3 .. --items_r4 .. --meta4 .. --out DIR"""
import argparse, copy, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec import ANSWER_PREFIX, LETTER_IDS  # noqa: E402
import nce  # noqa: E402
from nce import Injector28, build, enable_upper_checkpoint, match_widths, numeric_patches, plan  # noqa: E402
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "enew", "e3", "items_r4", "meta4", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
bank = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l); bank[r["id"]] = r
rows = {json.loads(l)["id"]: json.loads(l) for l in open(a.items_r4)}
ntok = {m["id"]: m["n_tokens"] for m in [json.loads(l) for l in open(a.meta4)][1:-1] if m["role"] in ("train", "dev", "gate")}
W = match_widths()
vis = lambda it: {k: copy.deepcopy(it[k]) for k in ("context", "question", "options", "series_text")}


def ctx_of(i):
    it = vis(bank[i])
    c = plan(tok, chat_prompt(tok, it, "full") + ANSWER_PREFIX, it)
    c["numeric"] = numeric_patches(it["series_text"])
    return c


inj = Injector28(model)


def fwd(c, grad):
    inj.ctx, inj.cap = c, {}
    with torch.set_grad_enabled(grad):
        lg = model(input_ids=c["ids"].cuda(), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    cap = dict(inj.cap); inj.ctx = None
    return lg, cap


def loss_of(lg, cap, i):
    l = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor(["ABC".index(rows[i]["gold_letter"])], device="cuda"))
    if "joint_logits" in cap.get("aux", {}):
        l = l + F.cross_entropy(cap["aux"]["joint_logits"][None], torch.tensor([rows[i]["joint_state"]], device="cuda"))
    return l


res = {}
train_ids = sorted((i for i, r in rows.items() if r["role"] == "train"), key=lambda i: ntok[i])
mid = train_ids[len(train_ids) // 2]
m = build("A", W["W_in"], W["H_C"]).cuda().float()
g = torch.Generator().manual_seed(43)
with torch.no_grad():
    for mm in (m.mc, m.mu):
        mm[-1].weight.copy_(torch.randn(mm[-1].weight.shape, generator=g) * 0.02); mm[-1].bias.copy_(torch.randn(mm[-1].bias.shape, generator=g) * 0.02)
inj.module = m
c = ctx_of(mid)
lg0, cap0 = fwd(c, True); loss_of(lg0, cap0, mid).backward()
g0 = {n: p.grad.clone() for n, p in m.named_parameters()}
m.zero_grad(set_to_none=True)
enable_upper_checkpoint(model)
lg1, cap1 = fwd(c, True); loss_of(lg1, cap1, mid).backward()
g1 = {n: p.grad.clone() for n, p in m.named_parameters()}
m.zero_grad(set_to_none=True)
lg2, _ = fwd(c, False)
rel = max(float((g0[n] - g1[n]).norm() / (g0[n].norm() + 1e-12)) for n in g0)
res["checkpoint_equivalence"] = {"item": mid, "logits_bitwise_grad_vs_ckpt": bool(torch.equal(lg0, lg1)), "logits_bitwise_nograd_vs_ckpt": bool(torch.equal(lg0, lg2)),
                                 "max_rel_grad_diff": rel, "base_grads_all_None": all(p.grad is None for p in model.parameters())}
print(json.dumps(res), flush=True)
# timing with checkpointing (A, non-zero) over a spread of lengths
tm = []
for q in (0, 0.25, 0.5, 0.75, 0.9, 1.0):
    i = train_ids[min(int(q * (len(train_ids) - 1)), len(train_ids) - 1)]
    c = ctx_of(i)
    torch.cuda.reset_peak_memory_stats()
    for rep in range(2):
        torch.cuda.synchronize(); t0 = time.time()
        lg, cap = fwd(c, True); loss_of(lg, cap, i).backward(); torch.cuda.synchronize()
        tt = time.time() - t0
        m.zero_grad(set_to_none=True)
        t0 = time.time()
        with torch.no_grad():
            fwd(c, False)
        torch.cuda.synchronize(); te = time.time() - t0
    tm.append({"id": i, "n_tokens": c["n_tokens"], "train_step_sec": round(tt, 3), "eval_sec": round(te, 3), "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
    print(tm[-1], flush=True)
res["timing_ckpt"] = tm
x = np.array([t["n_tokens"] for t in tm]); ct = np.polyfit(x, [t["train_step_sec"] for t in tm], 1); ce = np.polyfit(x, [t["eval_sec"] for t in tm], 1)
est = {"train_epoch_sec": float(sum(np.polyval(ct, ntok[i]) for i in train_ids)),
       "dev_eval_sec": float(sum(np.polyval(ce, ntok[i]) for i, r in rows.items() if r["role"] == "dev")),
       "gate_eval_sec": float(sum(np.polyval(ce, ntok[i]) for i, r in rows.items() if r["role"] == "gate"))}
est["per_arm_per_epoch_sec"] = est["train_epoch_sec"] + est["dev_eval_sec"]
res["estimate_ckpt"] = est
print(json.dumps(est), flush=True)

# answer reachability: free bounded messages (no module), optimised to flip the real argmax to a target letter
inj.module = None


class Free(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.v = torch.nn.Parameter(torch.zeros(3, 2560, device="cuda"))
        self.mem = type("S", (), {"source": "numeric"})()

    def forward(self, mem, q, c):
        return self.v, {}


reach = []
gate = sorted(i for i, r in rows.items() if r["role"] == "gate")
for i in (next(x for x in gate if rows[x]["y_und"] == 0), next(x for x in gate if rows[x]["y_und"] == 1)):
    c = ctx_of(i)
    with torch.no_grad():
        base = fwd(c, False)[0][LETTER_IDS]
    for target_role in (2, 0):                      # cannot option, then candidate 1
        tgt = c["perm"][target_role]
        if int(base.argmax()) == tgt:
            continue
        f = Free(); inj.module = f
        opt = torch.optim.Adam(f.parameters(), lr=0.5)
        hist = []
        for step in range(40):
            lg, cap = fwd(c, True)
            l = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor([tgt], device="cuda"))
            opt.zero_grad(); l.backward(); opt.step()
            hist.append((step, int(lg[LETTER_IDS].argmax()), round(float(l), 3)))
            if int(lg[LETTER_IDS].argmax()) == tgt:
                break
        with torch.no_grad():
            lgf, capf = fwd(c, False)
        reach.append({"id": i, "target_role": ["cand1", "cand2", "cannot"][target_role], "target_letter": "ABC"[tgt],
                      "base_letters": base.tolist(), "final_letters": lgf[LETTER_IDS].tolist(), "reached": int(lgf[LETTER_IDS].argmax()) == tgt,
                      "steps": len(hist), "msg_norm": capf["msg_norm"].tolist(), "res_norm": capf["res_norm"].tolist(),
                      "saturation": capf["sat"].tolist(), "full_vocab_argmax_letter": int(lgf.argmax()) in LETTER_IDS})
        print(reach[-1], flush=True)
        inj.module = None
res["reachability_free_messages"] = reach
res["peak_GB_overall"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
json.dump(res, open(os.path.join(a.out, "smoke6b.json"), "w"), indent=1)
