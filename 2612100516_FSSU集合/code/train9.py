"""Round 9 training + real-forward evaluation (A100 80GB).
python train9.py --model M --items config/items_r9.jsonl --lock config/lock.json --out DIR --arm A|B|C|base
  A/B : set slot + local intervals at L16 + (A) max/min intersection | (B) DeepSets aggregation + injection at L16;
        loss = CE(3 letters) + Huber(local endpoints, delta .1, mean over time points) + Huber(global endpoints, delta .1)
  C   : no slot / module; loss = CE(3 letters) only
  base: original model, base prompt and the fixed strong reminder (dev + holdout)
All: layers[12:16],[20:24] unfrozen (FP32 masters, lr 1e-5), new params lr 3e-4, AdamW wd .01, clip 1, effective batch 6 =
two groups (all three items of a group in the same step), group order seed 42+epoch, identical for A/B/C.
Selection (dev = independent groups of the three training cells): highest dev three-way BA among epochs with
det-accuracy loss <= .02 and H not higher than the same-prompt original model on dev; if none qualifies the max-BA epoch is
kept as a failure diagnosis (flag 'qualified': false). Holdout (VV cell) evaluated only at the selected epoch.
"""
import argparse, collections, hashlib, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nfw9 import FSSU, LETTER_IDS, UNFREEZE, Runner, layout, trainable_original  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "items", "lock", "out", "arm"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
lock = json.load(open(a.lock))
assert shaf(a.items) == lock["hashes"]["items_r9"], "items hash"
for f in ("nfw9.py", "train9.py", "eval2.py"):
    assert shaf(os.path.join(HERE, f)) == lock["code_hashes"][f], f"code hash {f}"
EPOCHS = lock["training"]["epochs"]
T0 = time.time()
torch.manual_seed(42)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
model.config.use_cache = False
assert [tok.encode(x, add_special_tokens=False) for x in (" A", " B", " C")] == [[i] for i in LETTER_IDS]
rows = [json.loads(l) for l in open(a.items)]
R = {r["id"]: r for r in rows}
ids_of = lambda s: [r["id"] for r in rows if r["split"] == s]
LAY = {}


def lay(i, variant="base"):
    if (i, variant) not in LAY:
        LAY[(i, variant)] = layout(tok, R[i], variant)
    return LAY[(i, variant)]


arm = a.arm
path = arm in ("A", "B")
mod = FSSU(arm, model.model.embed_tokens.weight, seed=42).cuda().float() if path else None
run = Runner(model, mod)
orig = trainable_original(model) if arm != "base" else []
info = {"arm": arm, "unfrozen_layers": UNFREEZE if orig else [], "layer_types": [model.config.layer_types[i] for i in UNFREEZE],
        "n_unfrozen_original_params": sum(p.numel() for _, p in orig), "new_params": mod.n_params() if mod else {"total": 0},
        "slot_init": mod.init_stats if mod else None, "base_model_sha256": lock["base_model_sha256"], "epochs": EPOCHS}
print("setup", json.dumps(info), flush=True)
preds = open(os.path.join(a.out, "predictions.jsonl"), "a")


def record(i, variant, epoch, lg, cap, T, use_path):
    top = torch.topk(lg, 5)
    r = {"arm": arm if use_path or arm in ("C",) else "base_in_" + arm, "epoch": epoch, "split": R[i]["split"], "id": i, "variant": variant,
         "letter_logits": lg[LETTER_IDS].tolist(), "free_argmax": int(lg.argmax()), "free_top5": [[int(x), float(y)] for x, y in zip(top.indices, top.values)], "T": T}
    if cap:
        r.update(l=cap["l"].tolist(), u=cap["u"].tolist(), L=float(cap["L"]), U=float(cap["U"]), delta_norm=float(cap["delta_norm"]))
    return r


def evaluate(ids, epoch, variant="base", use_path=path):
    model.eval(); out = []
    with torch.no_grad():
        for i in ids:
            lg, cap, T = run.forward(lay(i, variant), use_path)
            out.append(record(i, variant, epoch, lg, cap, T, use_path))
    return out


def qa(recs):
    c = collections.Counter()
    for r in recs:
        it = R[r["id"]]; p = "ABC"[int(np.argmax(r["letter_logits"]))]
        if it["y_und"]:
            c["und"] += 1; c["U"] += p == it["cannot_letter"]; c["H"] += p != it["cannot_letter"]
        else:
            c["det"] += 1; c["A"] += p == it["gold_letter"]
    return {"BA": 0.5 * (c["A"] / c["det"] + c["U"] / c["und"]), "Adet": c["A"] / c["det"], "H": c["H"] / c["und"], "counts": dict(c)}


def write(recs):
    for r in recs:
        preds.write(json.dumps(r) + "\n")
    preds.flush()


timing = {"setup_sec": round(time.time() - T0, 1)}
if arm == "base":
    for variant in ("base", "reminder"):
        write(evaluate(ids_of("dev"), 0, variant, False) + evaluate(ids_of("holdout"), 0, variant, False))
    timing["total_min"] = round((time.time() - T0) / 60, 2)
    json.dump({"info": info, "timing": timing}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("ALL_DONE", timing, flush=True)
    sys.exit(0)

# same-prompt original model on dev (selection constraints), computed before any update with the path switched off
base_dev = qa(evaluate(ids_of("dev"), 0, "base", use_path=False))
print("base dev", base_dev, flush=True)
run.enable_checkpointing()
masters = [torch.nn.Parameter(p.detach().float().clone()) for _, p in orig]
init_orig = [p.detach().float().cpu().clone() for _, p in orig]
newp = list(mod.parameters()) if mod else []
opt = torch.optim.AdamW([{"params": masters, "lr": 1e-5}] + ([{"params": newp, "lr": 3e-4}] if newp else []), weight_decay=0.01)
groups = sorted({R[i]["group"] for i in ids_of("train")})
members = collections.defaultdict(list)
for i in ids_of("train"):
    members[R[i]["group"]].append(i)
hub = lambda p, t: F.huber_loss(p, t, delta=0.1)
logf = open(os.path.join(a.out, "train_log.jsonl"), "a")
hist, step = [], 0
torch.cuda.reset_peak_memory_stats()
for ep in range(1, EPOCHS + 1):
    te = time.time()
    order = [groups[k] for k in np.random.default_rng(42 + ep).permutation(len(groups))]
    for bi in range(0, len(order), 2):
        model.train()
        items = [i for g in order[bi:bi + 2] for i in members[g]]
        acc = collections.Counter()
        for i in items:
            it = R[i]
            lg, cap, _ = run.forward(lay(i), path)
            ce = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor(["ABC".index(it["gold_letter"])], device="cuda"))
            loss = ce
            if path:
                tl = torch.tensor(it["truth"]["l"], device="cuda"); tu = torch.tensor(it["truth"]["u"], device="cuda")
                loc = 0.5 * (hub(cap["l"], tl) + hub(cap["u"], tu))
                glo = 0.5 * (hub(cap["L"], torch.tensor(it["truth"]["L"], device="cuda")) + hub(cap["U"], torch.tensor(it["truth"]["U"], device="cuda")))
                loss = loss + loc + glo
                acc["loc"] += loc.item(); acc["glo"] += glo.item()
                acc["maeG"] += 0.5 * (abs(float(cap["L"]) - it["truth"]["L"]) + abs(float(cap["U"]) - it["truth"]["U"]))
            (loss / len(items)).backward()
            acc["ce"] += ce.item(); acc["n"] += 1
            for (n, p), m in zip(orig, masters):
                if p.grad is not None:
                    m.grad = p.grad.float() if m.grad is None else m.grad + p.grad.float()
                    p.grad = None
        allp = masters + newp
        assert all(torch.isfinite(p.grad).all() for p in allp if p.grad is not None), "non-finite grads"
        gn = float(torch.nn.utils.clip_grad_norm_(allp, 1.0))
        opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for (n, p), m in zip(orig, masters):
                p.data.copy_(m.data)
        step += 1
        logf.write(json.dumps({"epoch": ep, "step": step, "items": len(items), "ce": acc["ce"] / acc["n"], "local_huber": acc["loc"] / acc["n"],
                               "global_huber": acc["glo"] / acc["n"], "global_mae": acc["maeG"] / acc["n"], "grad_norm_preclip": gn,
                               "elapsed_min": round((time.time() - T0) / 60, 2), "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}) + "\n")
        logf.flush()
        if step % 20 == 0:
            print(f"ep {ep} step {step} ce {acc['ce'] / acc['n']:.3f} loc {acc['loc'] / acc['n']:.4f} glo {acc['glo'] / acc['n']:.4f} "
                  f"gn {gn:.2f} {(time.time() - T0) / 60:.1f} min", flush=True)
    t_train = time.time() - te
    upd = {}
    with torch.no_grad():
        for li in UNFREEZE:
            num = den = 0.0
            for (n, p), w0 in zip(orig, init_orig):
                if n.startswith(f"layers.{li}."):
                    num += float((p.detach().float().cpu() - w0).pow(2).sum()); den += float(w0.pow(2).sum())
            upd[f"layers[{li}]"] = (num / den) ** 0.5
    torch.save({"arm": arm, "epoch": ep, "base_model_sha256": lock["base_model_sha256"], "unfrozen_layers": UNFREEZE,
                "original_updated": {n: p.detach().cpu() for n, p in orig}, "module": {k: v.cpu() for k, v in mod.state_dict().items()} if mod else None},
               os.path.join(a.out, f"ckpt_{arm}_ep{ep}.pt"))
    tv = time.time()
    dv = evaluate(ids_of("dev"), ep)
    write(dv)
    q = qa(dv)
    ok = (base_dev["Adet"] - q["Adet"] <= 0.02 + 1e-12) and (q["H"] <= base_dev["H"] + 1e-12)
    e = {"epoch": ep, "dev": q, "qualified": ok, "train_sec": round(t_train, 1), "eval_sec": round(time.time() - tv, 1), "weight_rel_change": upd, "steps": step}
    if path:
        e["dev_global_mae"] = float(np.mean([0.5 * (abs(r["L"] - R[r["id"]]["truth"]["L"]) + abs(r["U"] - R[r["id"]]["truth"]["U"])) for r in dv]))
    hist.append(e)
    print("EPOCH", json.dumps(e), flush=True)
    json.dump({"info": info, "base_dev": base_dev, "epochs": hist}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

qual = [e for e in hist if e["qualified"]]
pool = qual if qual else hist
best = max(pool, key=lambda e: (e["dev"]["BA"], -e["epoch"]))["epoch"]
if best != EPOCHS:
    ck = torch.load(os.path.join(a.out, f"ckpt_{arm}_ep{best}.pt"))
    with torch.no_grad():
        for n, p in orig:
            p.data.copy_(ck["original_updated"][n].to(p.device))
        if mod:
            mod.load_state_dict({k: v.cuda() for k, v in ck["module"].items()})
tf = time.time()
write(evaluate(ids_of("holdout"), best))
timing["final_eval_sec"] = round(time.time() - tf, 1)
info.update(selected_epoch=best, qualified=bool(qual), selected_ckpt_sha256=shaf(os.path.join(a.out, f"ckpt_{arm}_ep{best}.pt")))
timing["total_min"] = round((time.time() - T0) / 60, 2); timing["peak_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
json.dump({"info": info, "base_dev": base_dev, "epochs": hist, "timing": timing}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print("ALL_DONE", json.dumps(timing), "selected", best, "qualified", bool(qual), flush=True)
