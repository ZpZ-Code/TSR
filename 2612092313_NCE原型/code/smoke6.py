"""Real-forward / real-backprop smoke for NCE (Windows 3060). Decides nothing about results; measures memory and speed.
python smoke6.py --model M --enew .. --e3 .. --items_r4 .. --meta4 R4_extract_meta.jsonl --out DIR
"""
import argparse, copy, json, os, sys, time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec import ANSWER_PREFIX, LETTER_IDS  # noqa: E402
from nce import Injector28, build, match_widths, numeric_patches, plan  # noqa: E402
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "enew", "e3", "items_r4", "meta4", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
bank = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l)
        bank[r["id"]] = r
rows = {json.loads(l)["id"]: json.loads(l) for l in open(a.items_r4)}
meta = [json.loads(l) for l in open(a.meta4)][1:-1]
ntok = {m["id"]: m["n_tokens"] for m in meta if m["role"] in ("train", "dev", "gate")}
W = match_widths()
vis = lambda it: {k: copy.deepcopy(it[k]) for k in ("context", "question", "options", "series_text")}


def ctx_of(i):
    it = vis(bank[i])
    c = plan(tok, chat_prompt(tok, it, "full") + ANSWER_PREFIX, it)
    c["numeric"] = numeric_patches(it["series_text"])
    return c


inj = Injector28(model)
cap_norm = {}
hn = model.model.norm.register_forward_pre_hook(lambda m, a_: cap_norm.__setitem__("last", a_[0][0, -1].detach().float().clone()))


def fwd(ids, ctx=None, grad=False):
    inj.ctx, inj.cap = ctx, {}
    with torch.set_grad_enabled(grad):
        lg = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    cap = dict(inj.cap)
    inj.ctx = None
    return lg, cap


res = {"widths": W}
train_ids = sorted((i for i, r in rows.items() if r["role"] == "train"), key=lambda i: ntok[i])
longest = train_ids[-1]
gate = sorted(i for i, r in rows.items() if r["role"] == "gate")
ts = [longest, next(i for i in gate if rows[i]["y_und"] == 0), next(i for i in gate if rows[i]["y_und"] == 1)]
C = {i: ctx_of(i) for i in ts}
TX = {}
for k, t in enumerate(["What is the capital of France? Answer in one word.", "Write one short sentence about the ocean."]):
    pr = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    TX[f"text{k}"] = tok(pr, return_tensors="pt", add_special_tokens=False).input_ids
inj.remove()
ref, ref_last = {}, {}
for k in ts:
    ref[k] = fwd(C[k]["ids"])[0]; ref_last[k] = cap_norm["last"]
for k, v in TX.items():
    ref[k] = fwd(v)[0]
inj = Injector28(model)
eq = lambda x, y: bool(torch.equal(x, y))
res["bypass_ctx_none_bitwise"] = {k: eq(fwd(C[k]["ids"])[0], ref[k]) for k in ts} | {k: eq(fwd(v)[0], ref[k]) for k, v in TX.items()}
res["capture_only_bitwise"] = {k: eq(fwd(C[k]["ids"], C[k])[0], ref[k]) for k in ts}
res["plan"] = {k: {"n_tokens": C[k]["n_tokens"], "pos": C[k]["pos"], "perm": C[k]["perm"], "n_patches": int(C[k]["numeric"]["X"].shape[0]),
                   "n_l16_chunks": len(C[k]["chunks"]), "n_q": len(C[k]["qi"]),
                   "tokens_at_pos": [tok.decode([int(C[k]["ids"][0, p])]) for p in C[k]["pos"]]} for k in ts}
for arm in ("A", "B", "C"):
    m = build(arm, W["W_in"], W["H_C"]).cuda().float()
    inj.module = m
    r = {"zero_init_bitwise": {k: eq(fwd(C[k]["ids"], C[k])[0], ref[k]) for k in ts},
         "text_untouched": {k: eq(fwd(v)[0], ref[k]) for k, v in TX.items()}}
    # zero-init backward on the longest training item
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.time()
    lg, cap = fwd(C[longest]["ids"], C[longest], grad=True)
    torch.cuda.synchronize(); tf = time.time() - t0
    y = torch.tensor(LETTER_IDS.index(LETTER_IDS["ABC".index(rows[longest]["gold_letter"])]), device="cuda")
    loss = F.cross_entropy(lg[LETTER_IDS][None], y[None])
    if "joint_logits" in cap["aux"]:
        loss = loss + F.cross_entropy(cap["aux"]["joint_logits"][None], torch.tensor([rows[longest]["joint_state"]], device="cuda"))
    t1 = time.time(); loss.backward(); torch.cuda.synchronize(); tb = time.time() - t1
    gz = {n: (float(p.grad.norm()) if p.grad is not None else None) for n, p in m.named_parameters()}
    r["zero_init_backward"] = {"fwd_sec": round(tf, 2), "bwd_sec": round(tb, 2), "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                               "base_grads_all_None": all(p.grad is None for p in model.parameters()),
                               "module_grads_finite": all(v is None or v == v and v != float("inf") for v in gz.values()),
                               "n_params_tensors": len(gz), "n_nonzero_grad": sum(1 for v in gz.values() if v and v > 0),
                               "nonzero_grad_tensors": [n for n, v in gz.items() if v and v > 0]}
    m.zero_grad(set_to_none=True)
    # non-zero message: last layers N(0, 0.02)
    g = torch.Generator().manual_seed(43)
    with torch.no_grad():
        for mm in (m.mc, m.mu):
            mm[-1].weight.copy_(torch.randn(mm[-1].weight.shape, generator=g) * 0.02)
            mm[-1].bias.copy_(torch.randn(mm[-1].bias.shape, generator=g) * 0.02)
    nz = {}
    for k in ts:
        lg2, cap2 = fwd(C[k]["ids"], C[k])
        nz[k] = {"letters_ref": ref[k][LETTER_IDS].tolist(), "letters_on": lg2[LETTER_IDS].tolist(),
                 "full_vocab_maxabs_change": float((lg2 - ref[k]).abs().max()),
                 "last_position_written": (C[k]["n_tokens"] - 1) in C[k]["pos"],
                 "final_norm_input_last_pos_change": float((cap_norm["last"] - ref_last[k]).norm()),
                 "msg_norm": cap2["msg_norm"].tolist(), "res_norm": cap2["res_norm"].tolist(),
                 "bound_ok": bool((cap2["msg_norm"] <= 0.1 * cap2["res_norm"] * 1.0001).all()), "saturation": cap2["sat"].tolist()}
    r["nonzero"] = nz
    r["text_untouched_nonzero"] = {k: eq(fwd(v)[0], ref[k]) for k, v in TX.items()}
    torch.cuda.reset_peak_memory_stats()
    lg, cap = fwd(C[longest]["ids"], C[longest], grad=True)
    loss = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor([0], device="cuda"))
    if "joint_logits" in cap["aux"]:
        loss = loss + F.cross_entropy(cap["aux"]["joint_logits"][None], torch.tensor([rows[longest]["joint_state"]], device="cuda"))
    loss.backward()
    gz = {n: (float(p.grad.norm()) if p.grad is not None else None) for n, p in m.named_parameters()}
    r["nonzero_backward"] = {"peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "n_params_tensors": len(gz),
                             "n_nonzero_grad": sum(1 for v in gz.values() if v and v > 0),
                             "zero_or_none_grad_tensors": [n for n, v in gz.items() if not v],
                             "all_finite": all(v is None or (v == v and v != float("inf")) for v in gz.values()),
                             "base_grads_all_None": all(p.grad is None for p in model.parameters())}
    m.zero_grad(set_to_none=True)
    res[arm] = r
    print(arm, json.dumps({k: v for k, v in r.items() if k not in ("nonzero",)})[:1500], flush=True)
    del m
    inj.module = None
    torch.cuda.empty_cache()

# timing model: fwd+bwd (arm A, zero-init) on short / median / long training items + forward-only
m = build("A", W["W_in"], W["H_C"]).cuda().float()
inj.module = m
tm = []
for i in (train_ids[0], train_ids[len(train_ids) // 2], train_ids[-1]):
    c = ctx_of(i)
    for rep in range(2):
        torch.cuda.synchronize(); t0 = time.time()
        lg, cap = fwd(c["ids"], c, grad=True)
        loss = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor([0], device="cuda")) + F.cross_entropy(cap["aux"]["joint_logits"][None], torch.tensor([3], device="cuda"))
        loss.backward(); torch.cuda.synchronize(); t_tr = time.time() - t0
        t0 = time.time()
        with torch.no_grad():
            fwd(c["ids"], c)
        torch.cuda.synchronize(); t_ev = time.time() - t0
    tm.append({"id": i, "n_tokens": c["n_tokens"], "train_step_sec": round(t_tr, 3), "eval_sec": round(t_ev, 3)})
    m.zero_grad(set_to_none=True)
res["timing"] = tm
import numpy as np
x = np.array([t["n_tokens"] for t in tm]); yt = np.array([t["train_step_sec"] for t in tm]); ye = np.array([t["eval_sec"] for t in tm])
ct, ce = np.polyfit(x, yt, 1), np.polyfit(x, ye, 1)
tr_sec = float(sum(np.polyval(ct, ntok[i]) for i in train_ids))
dev_sec = float(sum(np.polyval(ce, ntok[i]) for i, r in rows.items() if r["role"] == "dev"))
gate_sec = float(sum(np.polyval(ce, ntok[i]) for i in gate))
res["estimate"] = {"train_epoch_sec": tr_sec, "dev_eval_sec": dev_sec, "gate_eval_sec": gate_sec,
                   "per_arm_per_epoch_sec": tr_sec + dev_sec}
res["peak_GB_overall"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
json.dump(res, open(os.path.join(a.out, "smoke6.json"), "w"), indent=1)
print(json.dumps(res["timing"]), json.dumps(res["estimate"]), flush=True)
