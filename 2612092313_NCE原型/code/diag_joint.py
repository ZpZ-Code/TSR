"""POST-HOC DIAGNOSTIC (not the prototype result): can the NCE joint path learn the 4-state label at all?
Rationale: in the locked run the joint-CE never went below the train class-prior entropy (1.039 nats) for A or B.
The joint head reads q / c at layers[27] output BEFORE the injection and the memory (numeric text or L16 pooling)
is not affected by the injection either, so the joint path can be computed exactly from a one-off cache.
This trains ONLY the joint path (joint CE; message MLPs unused) of the same NCE modules for many more steps.

phase cache : python diag_joint.py cache --model M --enew .. --e3 .. --items_r4 .. --out DIR   (GPU, one forward / item)
phase train : python diag_joint.py train --out DIR --variant A|B|A_nomem|A_shuf --opt locked|fast --seed S
Variants: A numeric memory; B L16 memory; A_nomem numeric memory with every patch masked (only the null token);
A_shuf numeric memory taken from a different item of the same split (fixed derangement, seed 0).
opt locked = AdamW 3e-4 wd .01 clip 1 (round-6 lock); fast = AdamW 1e-3 wd .01 no clip. 60 epochs, effective batch 8.
Selection: epoch with the lowest dev joint CE; GATE reported at that epoch only.
"""
import argparse, copy, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nce import L16_IDX, L_READ, build, match_widths, numeric_patches, plan, pool16  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("phase")
for k in ("model", "enew", "e3", "items_r4"):
    ap.add_argument("--" + k)
ap.add_argument("--out", required=True)
ap.add_argument("--variant", default="A")
ap.add_argument("--opt", default="locked")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--epochs", type=int, default=60)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

if a.phase == "cache":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from cec import ANSWER_PREFIX
    from prompts import chat_prompt
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    bank = {}
    for p in (a.enew, a.e3):
        for l in open(p):
            r = json.loads(l); bank[r["id"]] = r
    rows = [json.loads(l) for l in open(a.items_r4)]
    cap = {}
    bb = model.model
    h1 = bb.layers[L16_IDX].register_forward_hook(lambda m, i, o: cap.__setitem__("l16", (o[0] if isinstance(o, tuple) else o)[0].detach()))
    h2 = bb.layers[L_READ].register_forward_hook(lambda m, i, o: cap.__setitem__("l28", (o[0] if isinstance(o, tuple) else o)[0].detach()))
    C = {}
    with torch.no_grad():
        for r in rows:
            it = {k: copy.deepcopy(bank[r["id"]][k]) for k in ("context", "question", "options", "series_text")}
            c = plan(tok, chat_prompt(tok, it, "full") + ANSWER_PREFIX, it)
            model(input_ids=c["ids"].cuda(), use_cache=False, logits_to_keep=1)
            X = cap["l28"]
            C[r["id"]] = {"q": X[c["qi"]].float().mean(0).cpu(), "c": X[c["pos"][:2]].float().cpu(),
                          "mem16": {k: v.cpu() for k, v in pool16(cap["l16"], c["chunks"]).items()},
                          "numeric": numeric_patches(it["series_text"]), "numeric_masked": numeric_patches(it["series_text"], masked=True)}
    torch.save(C, os.path.join(a.out, "joint_cache.pt"))
    print("cached", len(C))
    sys.exit(0)

# ------------------------------------------------------------------ train phase
rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "../config/items_r4.jsonl"))}
C = torch.load(os.path.join(a.out, "joint_cache.pt"), weights_only=False)
W = match_widths()
ids = {rl: sorted(i for i, r in rows.items() if r["role"] == rl) for rl in ("train", "dev", "gate")}
shuf = {}
rs = np.random.RandomState(0)
for rl, L in ids.items():
    while True:
        p = rs.permutation(len(L))
        if all(p[k] != k for k in range(len(L))):
            break
    shuf.update({L[k]: L[p[k]] for k in range(len(L))})
arm = "B" if a.variant == "B" else "A"
m = build(arm, W["W_in"], W["H_C"], seed=a.seed).cuda().float()
dev_ = "cuda"


def mem_of(i):
    if a.variant == "B":
        mm = C[i]["mem16"]
    elif a.variant == "A_nomem":
        mm = C[i]["numeric_masked"]
    elif a.variant == "A_shuf":
        mm = C[shuf[i]]["numeric"]
    else:
        mm = C[i]["numeric"]
    return {k: v.to(dev_) for k, v in mm.items()}


def jl(i):
    _, aux = m(mem_of(i), C[i]["q"].to(dev_), C[i]["c"].to(dev_))
    return aux["joint_logits"]


def auc(y, s):
    y, s = np.array(y), np.array(s, float)
    pos, neg = s[y == 1], s[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def evaluate(L):
    m.eval()
    ys, ss, ce, okd, nd, ok, n11 = [], [], 0.0, 0, 0, 0, 0
    with torch.no_grad():
        for i in L:
            lg = jl(i); p = lg.softmax(-1).cpu().numpy(); r = rows[i]
            ce += float(F.cross_entropy(lg[None], torch.tensor([r["joint_state"]], device=dev_)))
            ys += [r["candidates"][0]["consistent"], r["candidates"][1]["consistent"]]; ss += [p[1] + p[3], p[2] + p[3]]
            am = int(p.argmax()); ok += am == r["joint_state"]; n11 += am == 3
            if not r["y_und"]:
                nd += 1; okd += am == r["joint_state"]
    m.train()
    return {"ce": ce / len(L), "cand_AUROC": auc(ys, ss), "joint_acc": ok / len(L), "det_joint_acc": okd / nd, "share_11": n11 / len(L)}


lr, clip = (3e-4, 1.0) if a.opt == "locked" else (1e-3, None)
opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
g = torch.Generator().manual_seed(42)
hist, best, t0 = [], None, time.time()
for ep in range(1, a.epochs + 1):
    perm = torch.randperm(len(ids["train"]), generator=g).tolist()
    opt.zero_grad(set_to_none=True); tl = 0.0; gns = []
    for k, j in enumerate(perm):
        i = ids["train"][j]
        loss = F.cross_entropy(jl(i)[None], torch.tensor([rows[i]["joint_state"]], device=dev_))
        (loss / 8).backward(); tl += loss.item()
        if (k + 1) % 8 == 0:
            gns.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(), clip if clip else 1e9)))
            opt.step(); opt.zero_grad(set_to_none=True)
    e = {"epoch": ep, "train_ce_online": tl / len(perm), "grad_norm_mean": float(np.mean(gns)),
         "train": evaluate(ids["train"]), "dev": evaluate(ids["dev"])}
    hist.append(e)
    if best is None or e["dev"]["ce"] < best[0]:
        best = (e["dev"]["ce"], ep, {k_: v.detach().clone() for k_, v in m.state_dict().items()})
m.load_state_dict(best[2])
res = {"variant": a.variant, "opt": a.opt, "seed": a.seed, "epochs": a.epochs, "selected_epoch": best[1],
       "prior_entropy_train": -sum(c / 240 * math.log(c / 240) for c in (56, 64, 120)),
       "at_selected": {"train": evaluate(ids["train"]), "dev": evaluate(ids["dev"]), "gate": evaluate(ids["gate"])},
       "final_epoch": {"train": hist[-1]["train"], "dev": hist[-1]["dev"]}, "history": hist, "sec": round(time.time() - t0, 1)}
json.dump(res, open(os.path.join(a.out, f"diag_{a.variant}_{a.opt}_s{a.seed}.json"), "w"), indent=1)
s = res["at_selected"]
print(a.variant, a.opt, a.seed, "sel", best[1], "train", round(s["train"]["ce"], 3), round(s["train"]["cand_AUROC"], 3),
      "dev", round(s["dev"]["ce"], 3), round(s["dev"]["cand_AUROC"], 3), "gate", round(s["gate"]["ce"], 3), round(s["gate"]["cand_AUROC"], 3),
      round(s["gate"]["det_joint_acc"], 3), "| final train ce", round(hist[-1]["train"]["ce"], 3), flush=True)
