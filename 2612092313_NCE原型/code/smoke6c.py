"""Smoke part 3: (a) speed of the longest items with expandable segments + empty_cache; (b) answer reachability of the
bounded option-token messages at layers[27]: free message vectors optimised (Adam, up to 100 steps) on 4 GATE items for
the locked bound 0.10 and, as a DIAGNOSTIC only, 0.30 and 1.00. Unit test, not a learning result.
python smoke6c.py --model M --enew .. --e3 .. --items_r4 .. --meta4 .. --out DIR"""
import argparse, copy, json, os, sys, time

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
enable_upper_checkpoint(model)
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


res = {"alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")}
train_ids = sorted((i for i, r in rows.items() if r["role"] == "train"), key=lambda i: ntok[i])
m = build("A", W["W_in"], W["H_C"]).cuda().float()
inj.module = m
tm = []
for i in train_ids[-6:]:
    c = ctx_of(i)
    torch.cuda.synchronize(); t0 = time.time()
    lg, cap = fwd(c, True)
    l = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor([0], device="cuda")) + F.cross_entropy(cap["aux"]["joint_logits"][None], torch.tensor([3], device="cuda"))
    l.backward(); torch.cuda.synchronize(); tt = time.time() - t0
    m.zero_grad(set_to_none=True); del lg, cap, l
    torch.cuda.empty_cache()
    t0 = time.time()
    with torch.no_grad():
        fwd(c, False)
    torch.cuda.synchronize(); te = time.time() - t0
    torch.cuda.empty_cache()
    tm.append({"id": i, "n_tokens": c["n_tokens"], "train_step_sec": round(tt, 2), "eval_sec": round(te, 2),
               "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "peak_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2)})
    print(tm[-1], flush=True)
res["timing_longest6"] = tm


class Free(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.v = torch.nn.Parameter(torch.zeros(3, 2560, device="cuda"))
        self.mem = type("S", (), {"source": "numeric"})()

    def forward(self, mem, q, c):
        return self.v, {}


gate = sorted(i for i, r in rows.items() if r["role"] == "gate")
picks = []
for t in ("T10_polarity", "T11_wrap", "T12_increments", "T14_tone"):
    picks.append(next(i for i in gate if rows[i]["template"] == t and rows[i]["y_und"] == 1))
reach = []
for bound in (0.10, 0.30, 1.00):
    nce.BOUND = bound
    for i in picks:
        c = ctx_of(i)
        inj.module = None
        with torch.no_grad():
            base = fwd(c, False)[0][LETTER_IDS]
        tgt = c["perm"][2]                                   # the cannot option (all picks are und items)
        if int(base.argmax()) == tgt:
            continue
        f = Free(); torch.nn.init.normal_(f.v, std=0.01); inj.module = f
        opt = torch.optim.Adam(f.parameters(), lr=0.3)
        best, steps, reached = 1e9, 0, False
        for step in range(100):
            lg, cap = fwd(c, True)
            margin = float(lg[LETTER_IDS][tgt] - torch.cat([lg[LETTER_IDS][:tgt], lg[LETTER_IDS][tgt + 1:]]).max())
            l = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor([tgt], device="cuda"))
            best = min(best, float(l)); steps = step + 1
            if margin > 0:
                reached = True
                break
            opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad():
            lgf, capf = fwd(c, False)
        r = {"bound": bound, "id": i, "target_letter": "ABC"[tgt], "base_letters": base.tolist(), "final_letters": lgf[LETTER_IDS].tolist(),
             "base_margin_to_target": float(base[tgt] - torch.cat([base[:tgt], base[tgt + 1:]]).max()),
             "final_margin": float(lgf[LETTER_IDS][tgt] - torch.cat([lgf[LETTER_IDS][:tgt], lgf[LETTER_IDS][tgt + 1:]]).max()),
             "reached": reached, "steps": steps, "best_ce": best, "msg_over_res": (capf["msg_norm"] / capf["res_norm"]).tolist(),
             "full_vocab_argmax_is_letter": int(lgf.argmax()) in LETTER_IDS}
        reach.append(r); print(r, flush=True)
        torch.cuda.empty_cache()
nce.BOUND = 0.10
res["reachability"] = reach
json.dump(res, open(os.path.join(a.out, "smoke6c.json"), "w"), indent=1)
