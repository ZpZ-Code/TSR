"""Round 8 training + real-forward evaluation on one A100 80GB.
python train8.py --model M --items config/items_r8.jsonl --lock config/lock.json --out DIR --arm A|B|C|base [--epochs 2]
  A    : NFW registers + layers[12:16],[20:24] unfrozen (FP32 masters, lr 1e-5) ; registers + heads lr 3e-4
  B    : same NFW, LLM frozen; registers + heads lr 3e-4
  C    : no registers; same unfrozen layers; heads read L24 at the candidate texts' last tokens and the last prompt position
  base : original model, no training; base prompt and the fixed strong reminder (eval2 REMINDER)
Loss per item: CE(3 letters) + 0.5 * mean BCE(2 candidates) + 0.5 * CE(4 states); per batch + 0.25 * mean over the batch's pairs
of mean over flipped candidates of max(0, 1 - (s_consistent_end - s_inconsistent_end)). Effective batch 8 items (gradient
accumulation, batch 1 forwards; both ends of a pair in the same optimizer batch). Same unit order / batches for A, B, C (seed 42).
Selection: epoch with the best dev15 (T15) three-way BA (ties -> earlier). Holdout + dev15_cf evaluated only at the selected epoch.
"""
import argparse, collections, hashlib, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nfw import LETTER_IDS, NFW, UNFREEZE, Workspace, layout, tensor_sha, trainable_original  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "items", "lock", "out", "arm"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--epochs", type=int, default=2)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
lock = json.load(open(a.lock))
assert shaf(a.items) == lock["hashes"]["items_r8"], "items hash"
for f in ("nfw.py", "train8.py", "eval2.py"):
    assert shaf(os.path.join(HERE, f)) == lock["code_hashes"][f], f"code hash {f}"
assert a.epochs == lock["training"]["epochs"], "epochs not the locked value"
T0 = time.time()
torch.manual_seed(42)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
model.config.use_cache = False
assert [tok.encode(x, add_special_tokens=False) for x in (" A", " B", " C")] == [[i] for i in LETTER_IDS]
rows = [json.loads(l) for l in open(a.items)]
R = {r["id"]: r for r in rows}
ids_of = lambda role: sorted(r["id"] for r in rows if r["role"] == role)
LAY = {}


def lay(i, variant="base"):
    k = (i, variant)
    if k not in LAY:
        LAY[k] = layout(tok, R[i]["visible"], variant)
        assert LAY[k]["letters"] == [c["letter"] for c in R[i]["candidates"]]
    return LAY[k]


arm = a.arm
regs = arm in ("A", "B")
ws = Workspace(model.model.embed_tokens.weight, registers=regs, seed=42).cuda().float()
nfw = NFW(model, ws)
orig = trainable_original(model, arm)
frozen_names = [n for n, p in model.named_parameters() if not p.requires_grad]
info = {"arm": arm, "register_init": ws.init_stats, "unfrozen_layers": UNFREEZE if arm in ("A", "C") else [],
        "layer_types": [model.config.layer_types[i] for i in UNFREEZE] if arm in ("A", "C") else [],
        "n_unfrozen_original_params": sum(p.numel() for _, p in orig), "n_new_params": sum(p.numel() for p in ws.parameters()),
        "n_frozen_tensors": len(frozen_names), "base_model_sha256": lock["base_model_sha256"]}
print("setup", json.dumps(info), flush=True)
t_h = time.time()
frozen_sha0 = tensor_sha([p for n, p in model.named_parameters() if not p.requires_grad]) if arm != "base" else None
info["frozen_hash_sec"] = round(time.time() - t_h, 1)
masters = [torch.nn.Parameter(p.detach().float().clone()) for _, p in orig]
init_orig = [p.detach().float().cpu().clone() for _, p in orig] if orig else []
newp = list(ws.parameters())
preds = open(os.path.join(a.out, "predictions.jsonl"), "a")


def record(i, role, variant, epoch, lg, cand, st, read, T):
    top = torch.topk(lg, 5)
    return {"arm": arm, "epoch": epoch, "role": role, "id": i, "variant": variant, "letter_logits": lg[LETTER_IDS].tolist(),
            "free_argmax": int(lg.argmax()), "free_top5": [[int(x), float(y)] for x, y in zip(top.indices, top.values)],
            "cand_logits": cand.tolist(), "state_logits": st.tolist(), "read_pos": read, "T": T}


def evaluate(role, ids, epoch, variant="base"):
    model.eval(); out = []
    with torch.no_grad():
        for i in ids:
            lg, cand, st, read, T = nfw.forward(lay(i, variant), regs)
            out.append(record(i, role, variant, epoch, lg, cand, st, read, T))
    return out


def ba3(recs):
    det = cor = und = can = 0
    for r in recs:
        it = R[r["id"]]; p = "ABC"[int(np.argmax(r["letter_logits"]))]
        if it["y_und"]:
            und += 1; can += p == it["cannot_letter"]
        else:
            det += 1; cor += p == it["gold_letter"]
    return 0.5 * (cor / det + can / und), {"A": [cor, det], "U": [can, und]}


def write(recs):
    for r in recs:
        preds.write(json.dumps(r) + "\n")
    preds.flush()


timing = {"setup_sec": round(time.time() - T0, 1)}
if arm == "base":
    for variant in ("base", "reminder"):
        for role in ("dev15", "dev15_cf", "idev6", "holdout"):
            write(evaluate(role, ids_of(role), 0, variant))
    timing["total_min"] = round((time.time() - T0) / 60, 2)
    json.dump({"info": info, "timing": timing}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("ALL_DONE", timing, flush=True)
    sys.exit(0)

# ------------------------------------------------------------------------------------------------ training
nfw.enable_checkpointing()
groups = ([{"params": masters, "lr": 1e-5}] if masters else []) + [{"params": newp, "lr": 3e-4}]
opt = torch.optim.AdamW(groups, weight_decay=0.01)
train_ids = ids_of("train")
cf_of = collections.defaultdict(list)
for i in ids_of("train_cf"):
    cf_of[R[i]["pair_id"]].append(i)
units = [[i] + cf_of.get(i, []) for i in train_ids]
assert sum(len(u) for u in units) == len(train_ids) + len(ids_of("train_cf"))


def batches(epoch):
    order = np.random.default_rng(42 + epoch).permutation(len(units))
    out, cur = [], []
    for k in order:
        u = units[k]
        if cur and sum(map(len, cur)) + len(u) > 8:
            out.append(cur); cur = []
        cur.append(u)
    if cur:
        out.append(cur)
    return out


def item_loss(i, out):
    lg, cand, st = out[0], out[1], out[2]
    it = R[i]
    ce = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor(["ABC".index(it["gold_letter"])], device="cuda"))
    y = torch.tensor([float(c["label"]) for c in it["candidates"]], device="cuda")
    bce = F.binary_cross_entropy_with_logits(cand, y)
    sce = F.cross_entropy(st[None], torch.tensor([it["state"]], device="cuda"))
    return ce, bce, sce


def rank_loss(o_i, o_v, i, v):
    fl = R[v]["variant"]["flip_idx"]
    terms = []
    for k in fl:
        lo, lv = R[i]["candidates"][k]["label"], R[v]["candidates"][k]["label"]
        assert lo != lv
        s_pos, s_neg = (o_i[1][k], o_v[1][k]) if lo else (o_v[1][k], o_i[1][k])
        terms.append(torch.clamp(1 - (s_pos - s_neg), min=0))
    return torch.stack(terms).mean()


def consistency(cand, st):
    """state implied by thresholded candidate probabilities vs argmax of the state head"""
    c = (torch.sigmoid(cand) > 0.5).long().tolist()
    return int(c[0] + 2 * c[1] != int(st.argmax()))


logf = open(os.path.join(a.out, "train_log.jsonl"), "a")
hist, step = [], 0
torch.cuda.reset_peak_memory_stats()
for ep in range(1, a.epochs + 1):
    te = time.time()
    B = batches(ep)
    for b in B:
        model.train()
        n_items = sum(map(len, b)); n_pairs = sum(len(u) > 1 for u in b)
        acc = collections.Counter()
        for u in b:
            outs = [nfw.forward(lay(i), regs) for i in u]
            tot = 0.0
            for i, o in zip(u, outs):
                ce, bce, sce = item_loss(i, o)
                tot = tot + (ce + 0.5 * bce + 0.5 * sce) / n_items
                acc["ce"] += ce.item(); acc["bce"] += bce.item(); acc["sce"] += sce.item(); acc["n"] += 1
                acc["incons"] += consistency(o[1].detach(), o[2].detach())
            if len(u) > 1:
                rk = torch.stack([rank_loss(outs[0], o, u[0], v) for v, o in zip(u[1:], outs[1:])]).mean()
                tot = tot + 0.25 * rk / n_pairs
                acc["rank"] += rk.item(); acc["np"] += 1
            tot.backward()
            for (n, p), m in zip(orig, masters):
                if p.grad is not None:
                    m.grad = p.grad.float() if m.grad is None else m.grad + p.grad.float()
                    p.grad = None
            del outs, tot
        allp = masters + newp
        bad = [k for k, p in enumerate(allp) if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"non-finite grads {bad[:5]}"
        gn = float(torch.nn.utils.clip_grad_norm_(allp, 1.0))
        gn_new = float(torch.norm(torch.stack([p.grad.norm() for p in newp if p.grad is not None])))
        opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for (n, p), m in zip(orig, masters):
                p.data.copy_(m.data)
        step += 1
        logf.write(json.dumps({"epoch": ep, "step": step, "items": n_items, "pairs": n_pairs, "ce": acc["ce"] / acc["n"],
                               "bce": acc["bce"] / acc["n"], "state_ce": acc["sce"] / acc["n"],
                               "rank": acc["rank"] / acc["np"] if acc["np"] else None, "cand_state_inconsistent": acc["incons"] / acc["n"],
                               "grad_norm_preclip": gn, "grad_norm_new_params": gn_new,
                               "elapsed_min": round((time.time() - T0) / 60, 2), "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}) + "\n")
        logf.flush()
        if step % 10 == 0:
            print(f"ep {ep} step {step}/{len(B) * a.epochs} ce {acc['ce'] / acc['n']:.3f} bce {acc['bce'] / acc['n']:.3f} "
                  f"sce {acc['sce'] / acc['n']:.3f} gn {gn:.2f} {(time.time() - T0) / 60:.1f} min peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    t_train = time.time() - te
    # weight-update evidence + checkpoint of the updated / new parameters only
    upd = {}
    if orig:
        with torch.no_grad():
            for li in UNFREEZE:
                num = den = 0.0
                for (n, p), w0 in zip(orig, init_orig):
                    if n.startswith(f"layers.{li}."):
                        num += float((p.detach().float().cpu() - w0).pow(2).sum()); den += float(w0.pow(2).sum())
                upd[f"layers[{li}]"] = {"rel_change": (num / den) ** 0.5, "type": model.config.layer_types[li]}
    ck = {"arm": arm, "epoch": ep, "base_model_sha256": lock["base_model_sha256"], "unfrozen_layers": UNFREEZE if orig else [],
          "original_updated": {n: p.detach().cpu() for n, p in orig}, "workspace": {k: v.cpu() for k, v in ws.state_dict().items()}}
    torch.save(ck, os.path.join(a.out, f"ckpt_{arm}_ep{ep}.pt"))
    tv = time.time()
    dev = evaluate("dev15", ids_of("dev15"), ep)
    idv = evaluate("idev6", ids_of("idev6"), ep)
    write(dev + idv)
    dba, cnt = ba3(dev)
    e = {"epoch": ep, "dev15_BA": dba, "dev15_counts": cnt, "idev6_BA": ba3(idv)[0], "steps": len(B), "train_sec": round(t_train, 1),
         "eval_sec": round(time.time() - tv, 1), "weight_update": upd,
         "reg_norms": {k: float(v.norm()) for k, v in ws.named_parameters() if k.startswith("reg_")}}
    hist.append(e)
    print("EPOCH", json.dumps(e), flush=True)
    json.dump({"info": info, "epochs": hist}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

best = max(range(len(hist)), key=lambda k: (hist[k]["dev15_BA"], -k)) + 1
if best != a.epochs:
    ck = torch.load(os.path.join(a.out, f"ckpt_{arm}_ep{best}.pt"))
    with torch.no_grad():
        for (n, p), m in zip(orig, masters):
            p.data.copy_(ck["original_updated"][n].to(p.device))
        ws.load_state_dict({k: v.cuda() for k, v in ck["workspace"].items()})
tf = time.time()
write(evaluate("holdout", ids_of("holdout"), best) + evaluate("dev15_cf", ids_of("dev15_cf"), best))
timing["final_eval_sec"] = round(time.time() - tf, 1)
frozen_sha1 = tensor_sha([p for n, p in model.named_parameters() if n in set(frozen_names)])
info["frozen_unchanged"] = frozen_sha0 == frozen_sha1
info["frozen_sha256"] = frozen_sha1
info["selected_epoch"] = best
info["selected_ckpt_sha256"] = shaf(os.path.join(a.out, f"ckpt_{arm}_ep{best}.pt"))
timing["total_min"] = round((time.time() - T0) / 60, 2)
timing["peak_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
json.dump({"info": info, "epochs": hist, "timing": timing}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print("ALL_DONE", json.dumps(timing), "selected", best, "frozen_unchanged", info["frozen_unchanged"], flush=True)
