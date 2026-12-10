"""Train arms A / B / C from the frozen cache, fit D on the training set, select epochs on dev, cached FP32 evaluation.
python train2.py --cache4 R4_CACHE --rot out/prep --items_r4 config/items_r4.jsonl --model M --out out/train
"""
import argparse, copy, glob, hashlib, json, os, sys, time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec import LETTER_IDS, LETTERS, letter_logits, rmsnorm_frozen  # noqa: E402
from cec2 import CEC2, Prior, build, collate, n_params, role_adapter_width, route_matrix, visible_perm  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("cache4", "rot", "items_r4", "model", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=True)
dev = "cuda"
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
T0 = time.time()
head = torch.load(os.path.join(a.cache4, "head.pt"))
w_norm, W3 = head["w_norm"].to(dev), head["W3"].to(dev)
Dp, Dm, rinfo = route_matrix(head["w_norm"], head["W3"])
Dp = Dp.to(dev)
C = {r: torch.load(os.path.join(a.cache4, f"cache_{r}.pt")) for r in ("train", "dev", "gate")}
C.update({r: torch.load(os.path.join(a.rot, f"cache_{r}.pt")) for r in ("rot1", "rot2")})
rows = {}
for l in open(a.items_r4):
    r = json.loads(l)
    rows[(r["role"], r["id"])] = r
EPOCHS, BS, LR, WD = 10, 8, 3e-4, 0.01
ids_of = lambda role: sorted(C[role])

# independent cross-check: visible mapping vs label manifest
mism = 0
for role in ("train", "dev", "gate"):
    for i in ids_of(role):
        pv = visible_perm(C[role][i]["options"])
        r = rows[(role, i)]
        pm = [LETTERS.index(r["candidates"][0]["letter"]), LETTERS.index(r["candidates"][1]["letter"]), LETTERS.index(r["cannot_letter"])]
        mism += pv != pm
print("visible mapping vs manifest mismatches:", mism, flush=True)


def target(role, i):
    r = rows[(role, i)]
    return LETTERS.index(r["gold_letter"]), r["joint_state"]


def forward(model, recs):
    b = collate(recs, dev)
    if model is None:
        delta, aux = torch.zeros_like(b["h"]), {}
    else:
        delta, aux = model(b)
    return b, delta, aux, letter_logits(b["h"], delta, w_norm, W3)


def ba_of(role, preds):
    det = cor = und = cann = 0
    for i, p in zip(ids_of(role), preds):
        r = rows[(role, i)]
        if r["y_und"]:
            und += 1; cann += LETTERS[p] == r["cannot_letter"]
        else:
            det += 1; cor += LETTERS[p] == r["gold_letter"]
    return 0.5 * (cor / det + cann / und), {"A": [cor, det], "U": [cann, und]}


def auc(y, s):
    y, s = torch.tensor(y), torch.tensor(s, dtype=torch.float64)
    pos, neg = s[y == 1], s[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).double().sum() + 0.5 * (d == 0).double().sum()) / d.numel())


@torch.no_grad()
def run(model, role):
    if model is not None:
        model.eval()
    ids, preds, P = ids_of(role), [], []
    for k in range(0, len(ids), 16):
        _, _, aux, lg = forward(model, [C[role][i] for i in ids[k:k + 16]])
        preds += lg.argmax(-1).tolist()
        if "p" in aux:
            P += aux["p"].tolist()
    return preds, P


def joint_stats(role, P):
    ys, ss, ok, okdet, ndet, n11 = [], [], 0, 0, 0, 0
    for i, p in zip(ids_of(role), P):
        r = rows[(role, i)]
        ys += [r["candidates"][0]["consistent"], r["candidates"][1]["consistent"]]
        ss += [p[1] + p[3], p[2] + p[3]]
        am = max(range(4), key=lambda k: p[k])
        ok += am == r["joint_state"]; n11 += am == 3
        if not r["y_und"]:
            ndet += 1; okdet += am == r["joint_state"]
    return {"cand_AUROC": auc(ys, ss), "state_acc": ok / len(P), "det_state_acc": okdet / ndet, "share_pred_11": n11 / len(P)}


nA = n_params(CEC2(Dp))
H_C, nC = role_adapter_width(nA, Dp)
info = {"params": {"A": nA, "B": nA, "C": nC, "H_C": H_C, "D": 1}, "route_matrix": rinfo, "visible_mapping_mismatches": mism,
        "sizes": {r: len(C[r]) for r in C}, "code_sha256": {f: shaf(os.path.join(HERE, f)) for f in ("train2.py", "cec2.py", "cec.py")},
        "torch": torch.__version__}
print(json.dumps(info), flush=True)

logf = open(os.path.join(a.out, "train_log.jsonl"), "w")
selected, tabs = {}, {}
train_ids = ids_of("train")
for arm in ("A", "B", "C"):
    model = build(arm, Dp, H_C).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator().manual_seed(42)
    ts, states, tab, step = time.time(), [], [], 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(train_ids), generator=g).tolist()
        for k in range(0, len(perm), BS):
            bid = [train_ids[j] for j in perm[k:k + BS]]
            b, delta, aux, lg = forward(model, [C["train"][i] for i in bid])
            y = torch.tensor([target("train", i)[0] for i in bid], device=dev)
            js = torch.tensor([target("train", i)[1] for i in bid], device=dev)
            l_ans = F.cross_entropy(lg, y)
            l_joint = F.cross_entropy(aux["joint_logits"], js) if "joint_logits" in aux else torch.zeros((), device=dev)
            loss = l_ans + (l_joint if arm == "A" else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")))
            opt.step()
            step += 1
            logf.write(json.dumps({"arm": arm, "epoch": ep, "step": step, "loss": loss.item(), "loss_answer": l_ans.item(),
                                   "loss_joint_monitor": l_joint.item(), "grad_norm": gn,
                                   "delta_norm_mean": delta.norm(dim=-1).mean().item(), "h_norm_mean": b["h"].norm(dim=-1).mean().item()}) + "\n")
        dp_, dP = run(model, "dev")
        tp_, tP = run(model, "train")
        dba, dcnt = ba_of("dev", dp_)
        e = {"epoch": ep, "dev_BA": dba, "dev_counts": dcnt, "train_BA": ba_of("train", tp_)[0]}
        if arm in ("A", "B"):
            e["joint_dev"], e["joint_train"] = joint_stats("dev", dP), joint_stats("train", tP)
        tab.append(e)
        states.append(copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}))
        print(arm, json.dumps(e), flush=True)
    best = max(range(EPOCHS), key=lambda e: (tab[e]["dev_BA"], -e))
    model.load_state_dict(states[best])
    selected[arm] = model.eval()
    tabs[arm] = {"epochs": tab, "selected_epoch": best + 1, "train_wall_sec": round(time.time() - ts, 1)}
    torch.save({"arm": arm, "epoch": best + 1, "state_dict": states[best], "H_C": H_C if arm == "C" else None}, os.path.join(a.out, f"adapter_{arm}.pt"))
logf.close()

# arm D: grid fit of the scalar on the training answer CE
ts = time.time()
grid = torch.round(torch.arange(-1000, 1001, dtype=torch.float64)) / 100.0
recs = [C["train"][i] for i in train_ids]
b = collate(recs, dev)
y = torch.tensor([target("train", i)[0] for i in train_ids], device=dev)
ce = []
with torch.no_grad():
    for v in grid.tolist():
        m = Prior(Dp, v).to(dev)
        d, _ = m(b)
        ce.append(F.cross_entropy(letter_logits(b["h"], d, w_norm, W3), y).item())
ce = torch.tensor(ce, dtype=torch.float64)
cands = torch.nonzero(ce == ce.min()).flatten().tolist()
bstar = min((grid[k].item() for k in cands), key=abs)
selected["D"] = Prior(Dp, bstar).to(dev).eval()
tabs["D"] = {"b": bstar, "train_CE_at_b": ce.min().item(), "train_CE_at_0": ce[1000].item(), "fit_wall_sec": round(time.time() - ts, 1),
             "dev_BA": ba_of("dev", run(selected["D"], "dev")[0])[0]}
torch.save({"arm": "D", "b": bstar}, os.path.join(a.out, "adapter_D.pt"))
print("D", json.dumps(tabs["D"]), flush=True)

# cached FP32 evaluation
from safetensors import safe_open
W = None
for fn in sorted(glob.glob(os.path.join(a.model, "*.safetensors"))):
    with safe_open(fn, "pt", device="cpu") as f:
        ks = [k for k in f.keys() if k.endswith("embed_tokens.weight") and "visual" not in k and "mtp" not in k]
        if ks:
            W = f.get_tensor(ks[0]).to(dev).float()
assert torch.equal(W[LETTER_IDS], W3)
out = open(os.path.join(a.out, "predictions_cached.jsonl"), "w")
with torch.no_grad():
    for arm, model in {"base": None, **selected}.items():
        for role in ("train", "dev", "gate", "rot1", "rot2"):
            ids = ids_of(role)
            for k in range(0, len(ids), 16):
                bid = ids[k:k + 16]
                b, delta, aux, lg = forward(model, [C[role][i] for i in bid])
                full = rmsnorm_frozen(b["h"] + delta, w_norm) @ W.T
                top = full.topk(3, -1)
                for n, i in enumerate(bid):
                    rec = {"arm": arm, "role": role, "id": i, "letter_logits": lg[n].tolist(), "pred3": LETTERS[int(lg[n].argmax())],
                           "free_argmax": int(top.indices[n, 0]), "free_top3": [[int(x), float(v)] for x, v in zip(top.indices[n], top.values[n])],
                           "delta_norm": float(delta[n].norm()), "h_norm": float(b["h"][n].norm()), "perm": b["perm"][n].tolist(),
                           "options": C[role][i]["options"]}
                    for kk in ("p", "r_role", "r_letter"):
                        if kk in aux:
                            rec[kk] = aux[kk][n].tolist()
                    out.write(json.dumps(rec) + "\n")
out.close()
json.dump({"info": info, "arms": tabs, "total_wall_sec": round(time.time() - T0, 1),
           "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}, open(os.path.join(a.out, "train_summary.json"), "w"), indent=1)
print("ALL_DONE", {k: v.get("selected_epoch", v.get("b")) for k, v in tabs.items()}, flush=True)
