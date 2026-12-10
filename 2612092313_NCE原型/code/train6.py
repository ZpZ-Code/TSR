"""Round-6 training + real-forward evaluation (Windows 3060). Base frozen bf16; module FP32; real forward every step.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train6.py --model M --enew .. --e3 .. --items_r4 .. --inter .. --out DIR [--arms A,B,C]
Outputs: adapter_<arm>_ep<k>.pt, train_log.jsonl (per optimizer step), epochs.json, predictions.jsonl (dev+GATE, base and
selected arms; A memory-masked on the 20 intervention items), timing.json.
"""
import argparse, copy, json, os, sys, time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec import ANSWER_PREFIX, LETTER_IDS  # noqa: E402
from nce import Injector28, build, enable_upper_checkpoint, match_widths, numeric_patches, plan  # noqa: E402
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "enew", "e3", "items_r4", "inter", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--arms", default="A,B,C")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--skip_base", action="store_true")
ap.add_argument("--budget_min", type=float, default=101.0)   # 115 total minus ~14 min already used by smoke tests
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
T0 = time.time()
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
W = match_widths()
vis = lambda it: {k: copy.deepcopy(it[k]) for k in ("context", "question", "options", "series_text")}
CTX = {}
for i, r in rows.items():
    it = vis(bank[i])
    c = plan(tok, chat_prompt(tok, it, "full") + ANSWER_PREFIX, it)
    c["numeric"] = numeric_patches(it["series_text"])
    assert ["ABC"[k] for k in c["perm"]] == [r["candidates"][0]["letter"], r["candidates"][1]["letter"], r["cannot_letter"]]
    CTX[i] = c
inter = json.load(open(a.inter))
for t, ids in inter.items():
    for i in ids:
        c = dict(CTX[i]); c["numeric"] = numeric_patches(bank[i]["series_text"], masked=True)
        CTX[("mask", i)] = c
ids_of = lambda role: sorted(i for i, r in rows.items() if r["role"] == role)
inj = Injector28(model)
timing = {"setup_sec": round(time.time() - T0, 1)}


def fwd(key, grad):
    inj.ctx, inj.cap = CTX[key], {}
    with torch.set_grad_enabled(grad):
        lg = model(input_ids=CTX[key]["ids"].cuda(), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    cap = dict(inj.cap); inj.ctx = None
    return lg, cap


def record(arm, role, key, lg, cap):
    i = key[1] if isinstance(key, tuple) else key
    top = torch.topk(lg, 3)
    rec = {"arm": arm, "role": role, "id": i, "letter_logits": lg[LETTER_IDS].tolist(), "pred3": "ABC"[int(lg[LETTER_IDS].argmax())],
           "free_argmax": int(lg.argmax()), "free_top3": [[int(x), float(y)] for x, y in zip(top.indices, top.values)],
           "perm": CTX[key]["perm"], "options": bank[i]["options"]}
    if "aux" in cap and "p" in cap["aux"]:
        rec["p"] = cap["aux"]["p"].detach().float().cpu().tolist()
    if "msg_norm" in cap:
        rec.update(msg_norm=cap["msg_norm"].tolist(), res_norm=cap["res_norm"].tolist(), sat=cap["sat"].tolist())
    return rec


def evaluate(arm, role, keys):
    out = []
    with torch.no_grad():
        for k in keys:
            lg, cap = fwd(k, False)
            out.append(record(arm, role, k, lg, cap))
            torch.cuda.empty_cache()
    return out


def ba(recs):
    det = cor = und = cann = 0
    for r in recs:
        it = rows[r["id"]]
        if it["y_und"]:
            und += 1; cann += r["pred3"] == it["cannot_letter"]
        else:
            det += 1; cor += r["pred3"] == it["gold_letter"]
    return 0.5 * (cor / det + cann / und), {"A": [cor, det], "U": [cann, und]}


def auc(y, s):
    y, s = torch.tensor(y), torch.tensor(s, dtype=torch.float64)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).double().sum() + 0.5 * (d == 0).double().sum()) / d.numel())


def joint(recs):
    ys, ss, ok, okd, nd, n11 = [], [], 0, 0, 0, 0
    for r in recs:
        it, p = rows[r["id"]], r["p"]
        ys += [it["candidates"][0]["consistent"], it["candidates"][1]["consistent"]]; ss += [p[1] + p[3], p[2] + p[3]]
        am = max(range(4), key=lambda k: p[k]); ok += am == it["joint_state"]; n11 += am == 3
        if not it["y_und"]:
            nd += 1; okd += am == it["joint_state"]
    return {"cand_AUROC": auc(ys, ss), "state_acc": ok / len(recs), "det_state_acc": okd / nd, "share_pred_11": n11 / len(recs)}


preds = open(os.path.join(a.out, "predictions.jsonl"), "w")
logf = open(os.path.join(a.out, "train_log.jsonl"), "w")
# base
tb = time.time()
for role in (() if a.skip_base else ("dev", "gate")):
    for r in evaluate("base", role, ids_of(role)):
        preds.write(json.dumps(r) + "\n")
timing["base_eval_sec"] = round(time.time() - tb, 1)
print("base done", timing, flush=True)
epochs, train_ids, stopped = {}, ids_of("train"), None
for arm in a.arms.split(","):
    m = build(arm, W["W_in"], W["H_C"]).cuda().float()
    inj.module = m
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
    g = torch.Generator().manual_seed(42)
    tab, step, dev_by_ep = [], 0, {}
    for ep in range(1, a.epochs + 1):
        el = (time.time() - T0) / 60
        per_ep = (timing.get("last_epoch_sec", 440)) / 60
        if el + per_ep > a.budget_min:
            stopped = f"{arm} epoch {ep} not started: elapsed {el:.1f} min + {per_ep:.1f} > budget {a.budget_min}"
            print("BUDGET STOP", stopped, flush=True)
            break
        te = time.time()
        m.train()
        perm = torch.randperm(len(train_ids), generator=g).tolist()
        acc = {"la": 0.0, "lj": 0.0, "n": 0, "sat": 0.0, "ratio": 0.0}
        online = []
        opt.zero_grad(set_to_none=True)
        for k, j in enumerate(perm):
            i = train_ids[j]
            lg, cap = fwd(i, True)
            la = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor(["ABC".index(rows[i]["gold_letter"])], device="cuda"))
            lj = F.cross_entropy(cap["aux"]["joint_logits"][None], torch.tensor([rows[i]["joint_state"]], device="cuda")) \
                if "joint_logits" in cap["aux"] else torch.zeros((), device="cuda")
            loss = la + (lj if arm in ("A", "B") else 0.0)
            (loss / 8).backward()
            acc["la"] += la.item(); acc["lj"] += lj.item(); acc["n"] += 1
            acc["sat"] += float(cap["sat"].mean()); acc["ratio"] += float((cap["msg_norm"] / cap["res_norm"]).mean())
            if "p" in cap["aux"]:
                online.append({"id": i, "p": cap["aux"]["p"].detach().float().cpu().tolist()})
            del lg, cap, la, lj, loss
            torch.cuda.empty_cache()
            if (k + 1) % 8 == 0:
                gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
                opt.step(); opt.zero_grad(set_to_none=True); step += 1
                logf.write(json.dumps({"arm": arm, "epoch": ep, "step": step, "loss_answer": acc["la"] / acc["n"], "loss_joint": acc["lj"] / acc["n"],
                                       "grad_norm_preclip": gn, "saturation": acc["sat"] / acc["n"], "msg_over_res": acc["ratio"] / acc["n"],
                                       "elapsed_min": round((time.time() - T0) / 60, 2)}) + "\n"); logf.flush()
                acc = {"la": 0.0, "lj": 0.0, "n": 0, "sat": 0.0, "ratio": 0.0}
        m.eval()
        torch.save({"arm": arm, "epoch": ep, "state_dict": {k_: v.detach().cpu() for k_, v in m.state_dict().items()}, "widths": W},
                   os.path.join(a.out, f"adapter_{arm}_ep{ep}.pt"))
        dev = evaluate(arm, "dev", ids_of("dev"))
        dev_by_ep[ep] = dev
        dba, cnt = ba(dev)
        e = {"epoch": ep, "dev_BA": dba, "dev_counts": cnt, "epoch_sec": round(time.time() - te, 1)}
        if arm in ("A", "B"):
            e["dev_joint"] = joint(dev); e["train_joint_online"] = joint(online)
        tab.append(e)
        timing["last_epoch_sec"] = time.time() - te
        print(arm, json.dumps(e), f"elapsed {(time.time() - T0) / 60:.1f} min", flush=True)
    epochs[arm] = {"epochs": tab}
    if not tab:
        continue
    best = max(range(len(tab)), key=lambda e: (tab[e]["dev_BA"], -e))
    epochs[arm]["selected_epoch"] = best + 1
    epochs[arm]["complete"] = len(tab) == a.epochs
    m.load_state_dict(torch.load(os.path.join(a.out, f"adapter_{arm}_ep{best + 1}.pt"))["state_dict"])
    m.eval()
    for r in dev_by_ep[best + 1]:
        preds.write(json.dumps(r) + "\n")
    tg = time.time()
    for r in evaluate(arm, "gate", ids_of("gate")):
        preds.write(json.dumps(r) + "\n")
    if arm == "A":
        for r in evaluate(arm, "mask", [("mask", i) for t in inter for i in inter[t]]):
            preds.write(json.dumps(r) + "\n")
    preds.flush()
    timing[f"{arm}_final_eval_sec"] = round(time.time() - tg, 1)
    json.dump({"epochs": epochs, "widths": W, "stopped": stopped, "timing": timing}, open(os.path.join(a.out, "epochs.json"), "w"), indent=1)
    inj.module = None
    del m, opt
    torch.cuda.empty_cache()
preds.close(); logf.close()
timing["total_min"] = round((time.time() - T0) / 60, 1)
timing["peak_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
json.dump({"epochs": epochs, "widths": W, "stopped": stopped, "timing": timing}, open(os.path.join(a.out, "epochs.json"), "w"), indent=1)
print("ALL_DONE", json.dumps(timing), "stopped:", stopped, flush=True)
