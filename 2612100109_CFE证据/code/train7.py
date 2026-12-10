"""Round 7 training of the small evidence modules on the cached L16 states (frozen LLM is not loaded).
python train7.py --cache DIR/cache_r7.pt --audit DIR/cache_audit.json --items_r7 config/items_r7.jsonl --lock config/lock.json \
                 --out DIR/train [--arms A,B,C,D] [--seeds 42,43]
Per (arm, seed): AdamW lr 3e-4 wd .01, batch 8 items (16 candidates), clip 1, 20 epochs; selection = epoch with the best macro
(over templates) candidate AUROC on the INTERNAL dev (ties -> earlier); the 120 held-out items are evaluated only with the selected
state. Writes adapter_<arm>_s<seed>.pt, predictions.jsonl (full-precision logits, all splits), epochs.json; for A seed 42 also the
held-out memory interventions (matched replacement memory, null memory).
"""
import argparse, copy, hashlib, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from batch7 import Store  # noqa: E402
from cfe import build, loss_fn, n_params, readout_width  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("cache", "audit", "items_r7", "lock", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--arms", default="A,B,C,D"); ap.add_argument("--seeds", default="42,43"); ap.add_argument("--epochs", type=int, default=20)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
lock = json.load(open(a.lock))
assert shaf(a.items_r7) == lock["hashes"]["items_r7"]
for f in ("cfe.py", "batch7.py", "train7.py"):
    assert shaf(os.path.join(HERE, f)) == lock["code_hashes"][f], f"code hash {f}"
audit = json.load(open(a.audit))
csha = shaf(a.cache)
assert csha == audit["cache_sha256"], "cache hash != cache_audit"
print("hash checks ok; cache", csha[:12], flush=True)
T0 = time.time()
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
cache = torch.load(a.cache, weights_only=False)
S = Store(cache, dev)
rows = [r for r in map(json.loads, open(a.items_r7)) if r["role"] in ("train", "idev", "holdout")]
assert [r["id"] for r in rows] == S.ids
NI = len(rows)
role = np.array([r["role"] for r in rows]); tmpl = np.array([r["template"] for r in rows])
Y = torch.tensor([float(c["label"]) for r in rows for c in r["candidates"]], device=dev)
TG = torch.tensor([c["target"] if c["valid"] else 0.0 for r in rows for c in r["candidates"]], device=dev)
VAL = torch.tensor([bool(c["valid"]) for r in rows for c in r["candidates"]], device=dev)
items_of = {rl: [n for n in range(NI) if role[n] == rl] for rl in ("train", "idev", "holdout")}
W = readout_width()


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def scores(m, items, mem_of=None, null_mem=False, bs=32):
    m.eval(); out = []
    with torch.no_grad():
        for k in range(0, len(items), bs):
            rr = [2 * n + j for n in items[k:k + bs] for j in (0, 1)]
            out.append(m(S.batch(rr, mem_of=mem_of, null_mem=null_mem))[0].double())
    return torch.cat(out).cpu().numpy()


def macro_auc(items, s):
    yy = Y.cpu().numpy()[[2 * n + j for n in items for j in (0, 1)]]
    tt = np.repeat(tmpl[items], 2)
    per = {t: auc(yy[tt == t], s[tt == t]) for t in sorted(set(tt))}
    return float(np.mean(list(per.values()))), per


# matched replacement memory for the held-out intervention (fixed, seed 42, no self-pairs)
rng = np.random.default_rng(42)
mem_map, no_match = {}, []
for n in items_of["holdout"]:
    L = sum(rows[n]["len"])
    cand = [k for k in items_of["holdout"] if k != n and tmpl[k] == tmpl[n] and rows[k]["n_series"] == rows[n]["n_series"]]
    cand = [cand[i] for i in rng.permutation(len(cand))]
    best = min(cand, key=lambda k: abs(sum(rows[k]["len"]) - L)) if cand else None
    if best is None or abs(sum(rows[best]["len"]) - L) > 0.2 * L:
        no_match.append(rows[n]["id"])
    else:
        mem_map[n] = best
json.dump({"pairs": {rows[n]["id"]: rows[k]["id"] for n, k in mem_map.items()}, "no_match": no_match,
           "len_ratio": {rows[n]["id"]: sum(rows[k]["len"]) / sum(rows[n]["len"]) for n, k in mem_map.items()}},
          open(os.path.join(a.out, "memory_pairs.json"), "w"), indent=1)

pred = open(os.path.join(a.out, "predictions.jsonl"), "w")


def dump(arm, seed, cond, items, s, epoch):
    for k, n in enumerate(items):
        pred.write(json.dumps({"arm": arm, "seed": seed, "cond": cond, "epoch": epoch, "id": rows[n]["id"], "role": rows[n]["role"],
                               "template": rows[n]["template"], "s": [float(s[2 * k]), float(s[2 * k + 1])]}) + "\n")


summary = {"readout_width": W, "params": {}, "runs": {}, "cache_sha256": csha}
for arm in a.arms.split(","):
    for seed in map(int, a.seeds.split(",")):
        m = build(arm, seed, W).to(dev)
        summary["params"][arm] = n_params(m)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
        g = torch.Generator().manual_seed(seed)
        hist, states, tr = [], {}, items_of["train"]
        (torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None); t_run = time.time()
        for ep in range(1, a.epochs + 1):
            m.train(); te = time.time()
            perm = [tr[i] for i in torch.randperm(len(tr), generator=g).tolist()]
            L, B, H, GN = [], [], [], []
            for k in range(0, len(perm), 8):
                its = perm[k:k + 8]
                rr = [2 * n + j for n in its for j in (0, 1)]
                s, _ = m(S.batch(rr))
                idx = torch.tensor(rr, device=dev)
                loss, bce, hub = loss_fn(arm, s, Y[idx], TG[idx], VAL[idx])
                opt.zero_grad(set_to_none=True); loss.backward()
                GN.append(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))); opt.step()
                L.append(loss.item()); B.append(bce.item()); H.append(hub.item())
            s_dev = scores(m, items_of["idev"])
            mac, per = macro_auc(items_of["idev"], s_dev)
            s_tr = scores(m, tr)
            mac_tr, _ = macro_auc(tr, s_tr)
            hist.append({"epoch": ep, "loss": float(np.mean(L)), "bce": float(np.mean(B)), "huber": float(np.mean(H)),
                         "grad_norm_mean": float(np.mean(GN)), "grad_norm_max": float(np.max(GN)), "clipped_frac": float(np.mean(np.array(GN) > 1)),
                         "idev_macro_auroc": mac, "idev_auroc": per, "train_macro_auroc": mac_tr, "sec": round(time.time() - te, 2)})
            states[ep] = {k_: v.detach().clone() for k_, v in m.state_dict().items()}
            print(arm, seed, ep, f"loss {np.mean(L):.4f} bce {np.mean(B):.4f} hub {np.mean(H):.4f} gn {np.mean(GN):.2f} "
                  f"train {mac_tr:.3f} idev {mac:.3f}", flush=True)
        best = max(hist, key=lambda h: (h["idev_macro_auroc"], -h["epoch"]))["epoch"]
        m.load_state_dict(states[best])
        torch.save({"arm": arm, "seed": seed, "epoch": best, "state_dict": {k_: v.cpu() for k_, v in states[best].items()}, "readout_width": W},
                   os.path.join(a.out, f"adapter_{arm}_s{seed}.pt"))
        for rl in ("train", "idev", "holdout"):
            dump(arm, seed, "orig", items_of[rl], scores(m, items_of[rl]), best)
        if arm == "A" and seed == 42:
            ho = items_of["holdout"]
            matched = [n for n in ho if n in mem_map]
            dump(arm, seed, "mem_replaced", matched, scores(m, matched, mem_of=mem_map), best)
            dump(arm, seed, "mem_null", ho, scores(m, ho, null_mem=True), best)
        pred.flush()
        summary["runs"][f"{arm}|{seed}"] = {"selected_epoch": best, "history": hist, "wall_sec": round(time.time() - t_run, 1),
                                           "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 3) if dev == "cuda" else None,
                                           "weights_sha256": shaf(os.path.join(a.out, f"adapter_{arm}_s{seed}.pt"))}
        json.dump(summary, open(os.path.join(a.out, "epochs.json"), "w"), indent=1)
        print("RUN_DONE", arm, seed, "selected", best, flush=True)
pred.close()
summary["total_min"] = round((time.time() - T0) / 60, 2); summary["device"] = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
json.dump(summary, open(os.path.join(a.out, "epochs.json"), "w"), indent=1)
print("ALL_DONE", summary["total_min"], "min", flush=True)
