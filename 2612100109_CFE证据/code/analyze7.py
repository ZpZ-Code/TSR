"""Round 7 analysis (CPU). Inputs: ../results/train/{predictions.jsonl.gz, epochs.json, memory_pairs.json}, ../config/items_r7.jsonl
python analyze7.py -> ../results/metrics.json, ../results/summary.md (tables), printed summary
"""
import collections, gzip, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("R7_RES", f"{HERE}/../results")
rows = {r["id"]: r for r in map(json.loads, open(f"{HERE}/../config/items_r7.jsonl")) if r["role"] in ("train", "idev", "holdout")}
P = collections.defaultdict(dict)
for l in gzip.open(f"{RES}/train/predictions.jsonl.gz", "rt"):
    x = json.loads(l)
    P[(x["arm"], x["seed"], x["cond"])][x["id"]] = np.array(x["s"], dtype=np.float64)
ARMS, SEEDS = ["A", "B", "C", "D"], [42, 43]
HOLD_T = ["T11_wrap", "T12_increments", "T14_tone"]
STATES = ["00", "01", "10", "11"]
sig = lambda s: 1 / (1 + np.exp(-s))


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def auprc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort"); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def bce(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def flat(ids, S=None, p_const=None):
    y, s, tg, va = [], [], [], []
    for i in ids:
        for j, c in enumerate(rows[i]["candidates"]):
            y.append(int(c["label"])); s.append(S[i][j] if S is not None else 0.0)
            tg.append(c["target"] if c["valid"] else np.nan); va.append(bool(c["valid"]))
    return np.array(y), np.array(s), np.array(tg, float), np.array(va)


ptrain = float(np.mean([c["label"] for r in rows.values() if r["role"] == "train" for c in r["candidates"]]))


def metrics(ids, S):
    y, s, tg, va = flat(ids, S)
    p = sig(s)
    out = {"n_items": len(ids), "n_cand": len(y), "n_pos": int(y.sum()), "AUROC": auc(y, s), "AUPRC": auprc(y, s), "BCE": bce(y, p),
           "BCE_const_prior": bce(y, np.full(len(y), ptrain))}
    m = np.tanh(s)
    out["margin_n"] = int(va.sum())
    out["margin_MAE"] = float(np.abs(m[va] - tg[va]).mean()) if va.any() else None
    out["margin_sign_agree"] = [int((np.sign(m[va]) == np.sign(tg[va])).sum()), int(va.sum())]
    conf = np.zeros((4, 4), int); det_ok = det_n = n11 = n00 = 0
    for i in ids:
        p1, p2 = sig(S[i])
        jp = [(1 - p1) * (1 - p2), (1 - p1) * p2, p1 * (1 - p2), p1 * p2]
        pr = int(np.argmax(jp)); tr = STATES.index(rows[i]["joint_state"])
        conf[tr, pr] += 1; n11 += pr == 3; n00 += pr == 0
        if rows[i]["joint_state"] in ("01", "10"):
            det_n += 1; det_ok += pr == tr
    out.update(confusion_true_x_pred=conf.tolist(), det_joint_acc=[det_ok, det_n], pred11=[n11, len(ids)], pred00=[n00, len(ids)])
    return out


def split_ids(role, t=None):
    return sorted(i for i, r in rows.items() if r["role"] == role and (t is None or r["template"] == t))


res = {"prior_train_pos_rate": ptrain, "tables": {}}
for (arm, seed, cond), S in sorted(P.items()):
    for role in ("train", "idev", "holdout"):
        ids_r = [i for i in split_ids(role) if i in S]
        if not ids_r:
            continue
        ts = sorted({rows[i]["template"] for i in ids_r})
        e = {"ALL": metrics(ids_r, S)}
        for t in ts:
            e[t] = metrics([i for i in ids_r if rows[i]["template"] == t], S)
        e["MACRO_AUROC"] = float(np.mean([e[t]["AUROC"] for t in ts]))
        if role == "holdout":
            acc = [i for i in ids_r if rows[i]["template"] in ("T11_wrap", "T12_increments")]
            e["family_accumulation(T11+T12)"] = metrics(acc, S)
        res["tables"][f"{arm}|{seed}|{cond}|{role}"] = e

# ---------------------------------------------------------------- screening + paired group bootstrap (held-out), per seed
hold = split_ids("holdout")
groups = {t: collections.defaultdict(list) for t in HOLD_T}
for i in hold:
    groups[rows[i]["template"]][rows[i]["group"]].append(i)


def pooled_auc(arm, seed, sel):
    y, s, _, _ = flat(sel, P[(arm, seed, "orig")])
    return auc(y, s)


res["screening"], res["bootstrap"] = {}, {}
for seed in SEEDS:
    if not all((a_, seed, "orig") in P for a_ in ARMS):
        continue
    T = lambda a_: res["tables"][f"{a_}|{seed}|orig|holdout"]["ALL"]
    pt = {a_: T(a_)["AUROC"] for a_ in ARMS}
    strong = max(["C", "D"], key=lambda a_: pt[a_])
    dj = T("A")["det_joint_acc"]
    res["screening"][seed] = {"A_holdout_AUROC": pt["A"], "A_AUROC>=0.65": pt["A"] >= 0.65,
                              "A_det_joint_acc": dj[0] / dj[1], "A_det_joint>=0.40": dj[0] / dj[1] >= 0.40,
                              "stronger_of_C_D": strong, "A-max(C,D)": pt["A"] - pt[strong], "A-max(C,D)>=0.05": pt["A"] - pt[strong] >= 0.05,
                              "A-B": pt["A"] - pt["B"], "A-B>0": pt["A"] - pt["B"] > 0, "AUROC": pt}
    res["screening"][seed]["PASS"] = all(res["screening"][seed][k] for k in ("A_AUROC>=0.65", "A_det_joint>=0.40", "A-max(C,D)>=0.05", "A-B>0"))
    rng = np.random.default_rng(42)
    D = {"A-B": ("A", "B"), "A-C": ("A", "C"), "A-D": ("A", "D"), f"A-{strong}(stronger)": ("A", strong), "B-C": ("B", "C"), "C-D": ("C", "D")}
    bs = {k: [] for k in D}; bs_t = {f"{k}|{t}": [] for k in D for t in HOLD_T}
    for _ in range(1000):
        sel, sel_t = [], {}
        for t in HOLD_T:
            ks = sorted(groups[t]); st = []
            for k in rng.integers(0, len(ks), len(ks)):
                st += groups[t][ks[k]]
            sel += st; sel_t[t] = st
        for k, (x, z) in D.items():
            bs[k].append(pooled_auc(x, seed, sel) - pooled_auc(z, seed, sel))
            for t in HOLD_T:
                bs_t[f"{k}|{t}"].append(pooled_auc(x, seed, sel_t[t]) - pooled_auc(z, seed, sel_t[t]))
    out = {}
    for k, (x, z) in D.items():
        point = pt[x] - pt[z]
        ci = np.nanpercentile(bs[k], [2.5, 97.5]).tolist()
        per_t = {t: res["tables"][f"{x}|{seed}|orig|holdout"][t]["AUROC"] - res["tables"][f"{z}|{seed}|orig|holdout"][t]["AUROC"] for t in HOLD_T}
        out[k] = {"point": point, "ci95": ci, "crosses_0": ci[0] <= 0 <= ci[1], "per_template_diff": per_t,
                  "per_template_ci95": {t: np.nanpercentile(bs_t[f"{k}|{t}"], [2.5, 97.5]).tolist() for t in HOLD_T},
                  "n_templates_same_sign_as_pooled": sum(np.sign(v) == np.sign(point) for v in per_t.values())}
    res["bootstrap"][seed] = out

# ---------------------------------------------------------------- memory interventions (A seed 42, held-out)
mi = {}
if ("A", 42, "mem_null") in P:
    O, R, N = P[("A", 42, "orig")], P[("A", 42, "mem_replaced")], P[("A", 42, "mem_null")]
    matched = sorted(R)
    js = lambda S, i: int(np.argmax([(1 - sig(S[i][0])) * (1 - sig(S[i][1])), (1 - sig(S[i][0])) * sig(S[i][1]),
                                     sig(S[i][0]) * (1 - sig(S[i][1])), sig(S[i][0]) * sig(S[i][1])]))
    for name, S, ids_c in (("replaced", R, matched), ("null", N, hold)):
        e = {"n_items": len(ids_c)}
        for t in [None] + HOLD_T:
            sel = [i for i in ids_c if t is None or rows[i]["template"] == t]
            yo, so, _, _ = flat(sel, O); yi, si, _, _ = flat(sel, S)
            e[t or "ALL"] = {"AUROC_orig": auc(yo, so), "AUROC_intervened": auc(yi, si), "drop": auc(yo, so) - auc(yi, si),
                             "mean_abs_ds": float(np.abs(so - si).mean()),
                             "joint_state_changed": [sum(js(O, i) != js(S, i) for i in sel), len(sel)]}
        mi[name] = e
    mp = json.load(open(f"{RES}/train/memory_pairs.json"))
    mi["pairs"] = {"matched": len(mp["pairs"]), "no_match": mp["no_match"], "len_ratio_range": [min(mp["len_ratio"].values()), max(mp["len_ratio"].values())]}
res["memory_interventions_A_s42"] = mi

# ---------------------------------------------------------------- training summary
ep = json.load(open(f"{RES}/train/epochs.json"))
res["runs"] = {k: {"selected_epoch": v["selected_epoch"], "idev_macro_auroc_selected": v["history"][v["selected_epoch"] - 1]["idev_macro_auroc"],
                   "train_macro_auroc_selected": v["history"][v["selected_epoch"] - 1]["train_macro_auroc"],
                   "wall_sec": v["wall_sec"], "peak_GB": v["peak_GB"], "weights_sha256": v["weights_sha256"],
                   "grad_norm_mean_by_epoch": [round(h["grad_norm_mean"], 3) for h in v["history"]],
                   "clipped_frac_by_epoch": [round(h["clipped_frac"], 3) for h in v["history"]],
                   "idev_macro_by_epoch": [round(h["idev_macro_auroc"], 4) for h in v["history"]],
                   "train_macro_by_epoch": [round(h["train_macro_auroc"], 4) for h in v["history"]],
                   "huber_by_epoch": [round(h["huber"], 4) for h in v["history"]], "bce_by_epoch": [round(h["bce"], 4) for h in v["history"]]}
               for k, v in ep["runs"].items()}
res["params"] = ep["params"]; res["readout_width"] = ep["readout_width"]; res["total_min"] = ep.get("total_min"); res["device"] = ep.get("device")
json.dump(res, open(f"{RES}/metrics.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ---------------------------------------------------------------- printed / markdown summary
L = []
f3 = lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
fr = lambda x: f"{x[0]}/{x[1]}"
for seed in SEEDS:
    L.append(f"\n### seed {seed}\n")
    L.append("| 臂 | 选中轮 | 内部dev宏AUROC | 留出AUROC | 留出AUPRC | 留出BCE（常数先验） | 留出宏AUROC | T11 | T12 | T14 | 可判定联合正确 | 预测11 | 预测00 | 裕量MAE | 符号一致 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        k = f"{arm}|{seed}|orig|holdout"
        if k not in res["tables"]:
            continue
        h = res["tables"][k]; a_ = h["ALL"]; rn = res["runs"][f"{arm}|{seed}"]
        L.append(f"| {arm} | {rn['selected_epoch']} | {f3(rn['idev_macro_auroc_selected'])} | {f3(a_['AUROC'])} | {f3(a_['AUPRC'])} | {f3(a_['BCE'])} ({f3(a_['BCE_const_prior'])}) | "
                 f"{f3(h['MACRO_AUROC'])} | {f3(h['T11_wrap']['AUROC'])} | {f3(h['T12_increments']['AUROC'])} | {f3(h['T14_tone']['AUROC'])} | "
                 f"{fr(a_['det_joint_acc'])} | {fr(a_['pred11'])} | {fr(a_['pred00'])} | {f3(a_['margin_MAE'])} | {fr(a_['margin_sign_agree'])} |")
open(f"{RES}/summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
for seed, v in res["screening"].items():
    print("screening", seed, json.dumps(v))
for seed, v in res["bootstrap"].items():
    for k, x in v.items():
        print("boot", seed, k, f"{x['point']:+.3f}", [round(c, 3) for c in x["ci95"]], {t: round(d, 3) for t, d in x["per_template_diff"].items()})
print("memory", json.dumps({k: (v if k == "pairs" else {t: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in e.items()} for t, e in v.items() if t != "n_items"}) for k, v in mi.items()}))
for k, v in res["runs"].items():
    print("run", k, "sel", v["selected_epoch"], "idev", v["idev_macro_by_epoch"], "train", v["train_macro_by_epoch"][-1], "gn", v["grad_norm_mean_by_epoch"][:3], v["grad_norm_mean_by_epoch"][-1])
for role in ("train", "idev"):
    for seed in SEEDS:
        print(role, seed, {a_: f3(res["tables"].get(f"{a_}|{seed}|orig|{role}", {}).get("MACRO_AUROC")) for a_ in ARMS})
