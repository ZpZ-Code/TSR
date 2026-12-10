"""Train the small modules from the frozen cache (arms A / B / C), select the epoch on dev only, then evaluate
base / A / B / C on train, dev, GATE and the intervention prompts (3-way letters + full-vocabulary next token).
python train_eval.py --cache out/cache --items_r4 config/items_r4.jsonl --model /home/TSR/models/TimeOmni-1-4B --out out/train
Runs on the Windows RTX 3060 in float32 (module only; the base model is NOT loaded — only its embedding matrix for
the full-vocabulary check). The base is frozen; no base parameter is ever trained.
"""
import argparse, copy, glob, hashlib, json, os, sys, time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec import CEC, LETTERS, LETTER_IDS, SharedAdapter, adapter_width_matching, build, collate, letter_logits, n_params, rmsnorm_frozen  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--items_r4", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--arms", default="A,B,C")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=True)
dev = "cuda"
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
T0 = time.time()

head = torch.load(os.path.join(a.cache, "head.pt"))
w_norm, W3 = head["w_norm"].to(dev), head["W3"].to(dev)
C = {r: torch.load(os.path.join(a.cache, f"cache_{r}.pt")) for r in ("train", "dev", "gate", "swap", "mask")}
rows = {(json.loads(l)["role"], json.loads(l)["id"]): json.loads(l) for l in open(a.items_r4)}
EPOCHS, BS, LR, WD = 10, 8, 3e-4, 0.01


def target(role, i):
    r = rows[(role, i)]
    return LETTERS.index(r["gold_letter"]), r["joint_state"]


def ids_of(role):
    return sorted(C[role])


def forward(model, recs):
    b = collate(recs, dev)
    if model is None:
        delta, aux = torch.zeros_like(b["h"]), {}
    else:
        delta, aux = model(b)
    return b, delta, aux, letter_logits(b["h"], delta, w_norm, W3)


def ba_of(role, preds):
    """3-way: preds = letter indices aligned with ids_of(role)"""
    det = cor = und = cann = 0
    for i, p in zip(ids_of(role), preds):
        r = rows[(role, i)]
        if r["y_und"]:
            und += 1; cann += LETTERS[p] == r["cannot_letter"]
        else:
            det += 1; cor += LETTERS[p] == r["gold_letter"]
    return 0.5 * (cor / det + cann / und), {"A": [cor, det], "U": [cann, und]}


@torch.no_grad()
def predict_letters(model, role):
    if model is not None:
        model.eval()
    out = []
    ids = ids_of(role)
    for k in range(0, len(ids), 16):
        _, _, _, lg = forward(model, [C[role][i] for i in ids[k:k + 16]])
        out += lg.argmax(-1).tolist()
    return out


# ------------------------------------------------------------------ parameter counts
nA = n_params(CEC())
H_C, nC = adapter_width_matching(nA)
info = {"params": {"A": nA, "B": nA, "C": nC, "H_C": H_C, "C_rel_diff": (nC - nA) / nA},
        "sizes": {r: len(C[r]) for r in C}, "code_sha256": {f: shaf(os.path.join(HERE, f)) for f in ("train_eval.py", "cec.py")},
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
print(json.dumps(info), flush=True)

# ------------------------------------------------------------------ training
logf = open(os.path.join(a.out, "train_log.jsonl"), "w")
selected, epoch_tab = {}, {}
train_ids = ids_of("train")
assert len(train_ids) == 240
for arm in a.arms.split(","):
    model = build(arm, H_C).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator().manual_seed(42)
    ts = time.time()
    states, tab, step = [], [], 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(train_ids), generator=g).tolist()
        for k in range(0, len(perm), BS):
            bid = [train_ids[j] for j in perm[k:k + BS]]
            b, delta, aux, lg = forward(model, [C["train"][i] for i in bid])
            y = torch.tensor([target("train", i)[0] for i in bid], device=dev)
            js = torch.tensor([target("train", i)[1] for i in bid], device=dev)
            l_ans = F.cross_entropy(lg, y)
            l_joint = F.cross_entropy(aux["joint_logits"], js) if arm != "C" else torch.zeros((), device=dev)
            loss = l_ans + (l_joint if arm == "A" else 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")))
            opt.step()
            step += 1
            logf.write(json.dumps({"arm": arm, "epoch": ep, "step": step, "loss": float(loss), "loss_answer": float(l_ans),
                                   "loss_joint_monitor": float(l_joint), "grad_norm": gn,
                                   "delta_norm_mean": float(delta.norm(dim=-1).mean())}) + "\n")
        dba, dcnt = ba_of("dev", predict_letters(model, "dev"))
        tba, _ = ba_of("train", predict_letters(model, "train"))
        tab.append({"epoch": ep, "dev_BA": dba, "dev_counts": dcnt, "train_BA": tba, "step": step})
        states.append(copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}))
        print(f"{arm} ep{ep} dev_BA {dba:.4f} {dcnt} train_BA {tba:.4f}", flush=True)
    best = max(range(EPOCHS), key=lambda e: (tab[e]["dev_BA"], -e))  # ties -> earlier epoch
    model.load_state_dict(states[best])
    selected[arm] = model.eval()
    epoch_tab[arm] = {"epochs": tab, "selected_epoch": best + 1, "train_wall_sec": round(time.time() - ts, 1), "steps": step}
    torch.save({"arm": arm, "epoch": best + 1, "state_dict": states[best], "H_C": H_C if arm == "C" else None,
                "params": nC if arm == "C" else nA}, os.path.join(a.out, f"adapter_{arm}.pt"))
logf.close()
json.dump({"info": info, "epochs": epoch_tab}, open(os.path.join(a.out, "train_summary.json"), "w"), indent=1)

# ------------------------------------------------------------------ evaluation (selected checkpoints only)
from safetensors import safe_open
st = sorted(glob.glob(os.path.join(a.model, "*.safetensors")))
W = None
for fn in st:
    with safe_open(fn, "pt", device="cpu") as f:
        keys = [k for k in f.keys() if k.endswith("embed_tokens.weight") and "mtp" not in k and "visual" not in k]
        if keys:
            assert len(keys) == 1 and W is None, keys
            W = f.get_tensor(keys[0]).to(dev).float()        # [V, 2560] tied lm_head
            info["embed_key"] = keys[0]
assert torch.equal(W[LETTER_IDS], W3), "letter rows differ from the loaded lm_head rows"
preds = open(os.path.join(a.out, "predictions.jsonl"), "w")
arms = {"base": None, **selected}
with torch.no_grad():
    for arm, model in arms.items():
        for role in ("train", "dev", "gate", "swap", "mask"):
            ids = ids_of(role)
            for k in range(0, len(ids), 16):
                bid = ids[k:k + 16]
                b, delta, aux, lg = forward(model, [C[role][i] for i in bid])
                full = rmsnorm_frozen(b["h"] + delta, w_norm) @ W.T     # [B, V]
                top = full.topk(3, -1)
                for n, i in enumerate(bid):
                    rec = {"arm": arm, "role": role, "id": i, "letter_logits": lg[n].tolist(), "pred3": LETTERS[int(lg[n].argmax())],
                           "free_argmax": int(top.indices[n, 0]), "free_top3": [[int(x), float(y)] for x, y in zip(top.indices[n], top.values[n])],
                           "free_letter_logits": full[n, LETTER_IDS].tolist(), "delta_norm": float(delta[n].norm()),
                           "real_base_letter_logits": C[role][i]["real_letter_logits"].tolist(), "real_base_argmax": C[role][i]["real_argmax"],
                           "options": C[role][i]["options"]}
                    if "p" in aux:
                        rec.update(p_joint=aux["p"][n].tolist(), s=aux["s"][n].tolist(), j=float(aux["j"][n]))
                    preds.write(json.dumps(rec) + "\n")
preds.close()
del W
torch.cuda.empty_cache()
json.dump({"info": info, "epochs": epoch_tab, "total_wall_sec": round(time.time() - T0, 1),
           "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)},
          open(os.path.join(a.out, "train_summary.json"), "w"), indent=1)
print("ALL_DONE", {k: v["selected_epoch"] for k, v in epoch_tab.items()}, f"{time.time() - T0:.0f}s", flush=True)
