"""Primary evaluation: REAL bf16 forward with each trained module injected (base / A / B / C / D) on GATE160 and the
40 rotated prompts (original order = the GATE run). One full forward per (prompt, arm).
python real_eval.py --model M --enew .. --e3 .. --items_r4 .. --inter .. --cache4 .. --train out/train --out out/real
"""
import argparse, copy, json, os, sys, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec import ANSWER_PREFIX, LETTER_IDS, make_ctx  # noqa: E402
from cec2 import Injector2, build, route_matrix, visible_perm  # noqa: E402
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "enew", "e3", "items_r4", "inter", "cache4", "train", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
head = torch.load(os.path.join(a.cache4, "head.pt"))
Dp, _, _ = route_matrix(head["w_norm"], head["W3"])
mods = {}
for arm in ("A", "B", "C"):
    ck = torch.load(os.path.join(a.train, f"adapter_{arm}.pt"))
    m = build(arm, Dp, ck["H_C"]).cuda().float().eval()
    m.load_state_dict(ck["state_dict"])
    mods[arm] = m
mods["D"] = build("D", Dp, b=torch.load(os.path.join(a.train, "adapter_D.pt"))["b"]).cuda().float().eval()
bank = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l)
        bank[r["id"]] = r
rows = [json.loads(l) for l in open(a.items_r4)]
gate_cache = torch.load(os.path.join(a.cache4, "cache_gate.pt"))
inter = json.load(open(a.inter))
vis = lambda it: {k: copy.deepcopy(it[k]) for k in ("context", "question", "options", "series_text")}
jobs = [("gate", r["id"], vis(bank[r["id"]])) for r in sorted(rows, key=lambda r: r["id"]) if r["role"] == "gate"]
for t, ids in inter.items():
    for i in ids:
        it = vis(bank[i])
        txt = [o.split(". ", 1)[1] for o in it["options"]]
        for k in (1, 2):
            rt = copy.deepcopy(it)
            rt["options"] = [f"{'ABC'[j]}. {txt[(j - k) % 3]}" for j in range(3)]
            jobs.append((f"rot{k}", i, rt))
inj = Injector2(model, None)
out = open(os.path.join(a.out, "predictions_real.jsonl"), "w")
base_check = []
for n, (role, i, it) in enumerate(jobs):
    pr = chat_prompt(tok, it, "full") + ANSWER_PREFIX
    ids_t, ctx = make_ctx(tok, model, it, pr)
    ctx["perm"] = visible_perm(it["options"])
    for arm in ("base", "A", "B", "C", "D"):
        inj.module = None if arm == "base" else mods[arm]
        inj.ctx, inj.cap = ctx, {}
        with torch.no_grad():
            lg = model(input_ids=ids_t.cuda(), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        cap = dict(inj.cap)
        inj.ctx = None
        top = torch.topk(lg, 3)
        rec = {"arm": arm, "role": role, "id": i, "letter_logits": lg[LETTER_IDS].tolist(), "pred3": "ABC"[int(lg[LETTER_IDS].argmax())],
               "free_argmax": int(lg.argmax()), "free_top3": [[int(x), float(y)] for x, y in zip(top.indices, top.values)],
               "h_norm": float(cap["h"].norm()), "delta_norm": float(cap["delta"].norm()) if "delta" in cap else 0.0,
               "perm": ctx["perm"], "options": it["options"]}
        for k in ("p", "r_role", "r_letter"):
            if k in cap and cap[k] is not None:
                rec[k] = cap[k].tolist()
        out.write(json.dumps(rec) + "\n")
        if arm == "base" and role == "gate":
            old = gate_cache[i]["real_letter_logits"]
            base_check.append({"id": i, "maxabs_vs_r4_real": float((lg[LETTER_IDS].cpu() - old).abs().max()),
                               "same_free_argmax": int(lg.argmax()) == gate_cache[i]["real_argmax"]})
    if n % 25 == 0:
        print(n, len(jobs), role, i, f"{time.time() - t0:.0f}s", flush=True)
out.close()
json.dump({"base_vs_round4_real": {"max_abs": max(x["maxabs_vs_r4_real"] for x in base_check),
                                   "n_exact": sum(x["maxabs_vs_r4_real"] == 0 for x in base_check),
                                   "same_free_argmax": sum(x["same_free_argmax"] for x in base_check), "n": len(base_check)},
           "n_forwards": len(jobs) * 5, "wall_sec": round(time.time() - t0, 1),
           "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}, open(os.path.join(a.out, "real_meta.json"), "w"), indent=1)
print("REAL_DONE", time.time() - t0, flush=True)
