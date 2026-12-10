"""Round-5 analysis (CPU). Inputs (copied from Windows): results/predictions_real.jsonl.gz, results/predictions_cached.jsonl.gz.
python analyze2.py -> results/metrics.json (+ printed summary)
"""
import collections, gzip, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = f"{HERE}/../results"
GATE = ["T10_polarity", "T11_wrap", "T12_increments", "T14_tone"]
ARMS = ["base", "A", "B", "C", "D"]
LET_IDS = {357: "A", 417: "B", 351: "C"}
CANNOT = "Cannot be determined from the given data"
rows = {}
for l in open(f"{HERE}/../config/items_r4.jsonl"):
    r = json.loads(l)
    rows[(r["role"], r["id"])] = r


def load(fn):
    P = {}
    for l in gzip.open(fn, "rt"):
        r = json.loads(l)
        P[(r["arm"], r["role"], r["id"])] = r
    return P


REAL, CACH = load(f"{RES}/predictions_real.jsonl.gz"), load(f"{RES}/predictions_cached.jsonl.gz")
opt_map = lambda p: {o.split(". ", 1)[0]: o.split(". ", 1)[1] for o in p["options"]}


def gold_text(i):
    r = rows[("gate", i)]
    return CANNOT if r["y_und"] else {c["letter"]: c["text"] for c in r["candidates"]}[r["gold_letter"]]


def sem(p, proto):
    L = p["pred3"] if proto == "3way" else LET_IDS.get(p["free_argmax"])
    return None if L is None else opt_map(p)[L]


def outcome(P, arm, role, i, proto, labrole="gate"):
    p, r = P[(arm, role, i)], rows[(labrole, i)]
    s = sem(p, proto)
    if s is None:
        return "I"
    if r["y_und"]:
        return "U" if s == CANNOT else "H"
    return "A" if s == gold_text(i) else ("O" if s == CANNOT else "W")


def summ(outs, yu):
    und = [o for o, y in zip(outs, yu) if y]; det = [o for o, y in zip(outs, yu) if not y]
    c = lambda lst, k: sum(o == k for o in lst)
    m = {"H": [c(und, "H"), len(und)], "U": [c(und, "U"), len(und)], "I_und": [c(und, "I"), len(und)],
         "A": [c(det, "A"), len(det)], "O": [c(det, "O"), len(det)], "W": [c(det, "W"), len(det)], "I_det": [c(det, "I"), len(det)]}
    m["BA"] = 0.5 * (m["A"][0] / len(det) + m["U"][0] / len(und))
    return m


gids = sorted(i for (rl, i) in rows if rl == "gate")
tmpl = {i: rows[("gate", i)]["template"] for i in gids}
yu = {i: rows[("gate", i)]["y_und"] for i in gids}
res = {"tables": {}}
for src, P in (("real", REAL), ("cached", CACH)):
    for proto in ("3way", "free"):
        for arm in ARMS:
            for t in [None] + GATE:
                ids = [i for i in gids if t is None or tmpl[i] == t]
                res["tables"][f"{src}|{proto}|{arm}|{t or 'ALL'}"] = summ([outcome(P, arm, "gate", i, proto) for i in ids], [yu[i] for i in ids])
            res["tables"][f"{src}|{proto}|{arm}|MACRO_BA"] = float(np.mean([res["tables"][f"{src}|{proto}|{arm}|{t}"]["BA"] for t in GATE]))

# real vs cached disagreement
res["real_vs_cached"] = {}
for arm in ARMS:
    d3 = sum(REAL[(arm, "gate", i)]["pred3"] != CACH[(arm, "gate", i)]["pred3"] for i in gids)
    df = sum(REAL[(arm, "gate", i)]["free_argmax"] != CACH[(arm, "gate", i)]["free_argmax"] for i in gids)
    mx = max(float(np.abs(np.array(REAL[(arm, "gate", i)]["letter_logits"]) - np.array(CACH[(arm, "gate", i)]["letter_logits"])).max()) for i in gids)
    res["real_vs_cached"][arm] = {"3way_argmax_diff": [d3, len(gids)], "free_argmax_diff": [df, len(gids)], "max_abs_letter_logit": mx}

# norms and full-vocabulary effects (real)
res["norms"] = {}
for arm in ARMS:
    dn = [REAL[(arm, "gate", i)]["delta_norm"] for i in gids]; hn = [REAL[(arm, "gate", i)]["h_norm"] for i in gids]
    ch = sum(REAL[(arm, "gate", i)]["free_argmax"] != REAL[("base", "gate", i)]["free_argmax"] for i in gids)
    inv = sum(REAL[(arm, "gate", i)]["free_argmax"] not in LET_IDS for i in gids)
    res["norms"][arm] = {"delta_norm_mean": float(np.mean(dn)), "delta_norm_max": float(np.max(dn)), "h_norm_mean": float(np.mean(hn)),
                         "ratio_mean": float(np.mean(np.array(dn) / np.array(hn))), "free_argmax_changed_vs_base": [ch, len(gids)], "free_invalid": [inv, len(gids)]}

# bootstrap + screening (real, 3-way)
O = {arm: {i: outcome(REAL, arm, "gate", i, "3way") for i in gids} for arm in ARMS}


def st(sel, arm):
    o = [O[arm][i] for i in sel]; y = [yu[i] for i in sel]
    nu = sum(y); nd = len(y) - nu
    return {"BA": 0.5 * (sum(a == "A" for a, b in zip(o, y) if not b) / nd + sum(a == "U" for a, b in zip(o, y) if b) / nu),
            "H": sum(a == "H" for a, b in zip(o, y) if b) / nu, "Adet": sum(a == "A" for a, b in zip(o, y) if not b) / nd}


pt = {arm: st(gids, arm) for arm in ARMS}
strong = max(["B", "C", "D"], key=lambda x: pt[x]["BA"])
groups = {t: collections.defaultdict(list) for t in GATE}
for i in gids:
    groups[tmpl[i]][rows[("gate", i)]["context_sha256"]].append(i)
D = {"BA_A-stronger": lambda s: s["A"]["BA"] - s[strong]["BA"], "BA_A-B": lambda s: s["A"]["BA"] - s["B"]["BA"],
     "BA_A-C": lambda s: s["A"]["BA"] - s["C"]["BA"], "BA_A-D": lambda s: s["A"]["BA"] - s["D"]["BA"],
     "BA_A-base": lambda s: s["A"]["BA"] - s["base"]["BA"], "BA_C-base": lambda s: s["C"]["BA"] - s["base"]["BA"],
     "BA_D-base": lambda s: s["D"]["BA"] - s["base"]["BA"], "H_base-A": lambda s: s["base"]["H"] - s["A"]["H"],
     "Adet_base-A": lambda s: s["base"]["Adet"] - s["A"]["Adet"]}
rng = np.random.default_rng(42)
bs = {k: [] for k in D}
for _ in range(1000):
    sel = []
    for t in GATE:
        ks = list(groups[t])
        for k in rng.integers(0, len(ks), len(ks)):
            sel += groups[t][ks[k]]
    s = {arm: st(sel, arm) for arm in ARMS}
    for k, f in D.items():
        bs[k].append(f(s))
res["gate_point_real"] = pt
res["bootstrap_real"] = {k: {"point": f(pt), "ci95": np.percentile(bs[k], [2.5, 97.5]).tolist()} for k, f in D.items()}
res["bootstrap_real"]["stronger_of_BCD"] = strong
c1 = D["BA_A-stronger"](pt) >= 0.05; c2 = D["H_base-A"](pt) >= 0.10; c3 = D["Adet_base-A"](pt) <= 0.02
res["screening"] = {"BA_A-max(B,C,D)>=0.05": c1, "H_base-H_A>=0.10": c2, "Adet_loss<=0.02": c3, "PASS": bool(c1 and c2 and c3)}


# candidate evidence (A real; B reference)
def auc(y, s):
    y, s = np.array(y), np.array(s, float)
    pos, neg = s[y == 1], s[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


res["candidate"] = {}
for arm in ("A", "B"):
    for t in [None] + GATE:
        ids = [i for i in gids if t is None or tmpl[i] == t]
        ys, ss = [], []
        conf = np.zeros((4, 4), int)
        okdet = ndet = n11 = 0
        for i in ids:
            r, p = rows[("gate", i)], REAL[(arm, "gate", i)]["p"]
            ys += [r["candidates"][0]["consistent"], r["candidates"][1]["consistent"]]; ss += [p[1] + p[3], p[2] + p[3]]
            am = int(np.argmax(p)); conf[r["joint_state"], am] += 1; n11 += am == 3
            if not r["y_und"]:
                ndet += 1; okdet += am == r["joint_state"]
        res["candidate"][f"{arm}|{t or 'ALL'}"] = {"cand_AUROC": auc(ys, ss), "det_joint_acc": [okdet, ndet], "share_pred_11": [n11, len(ids)],
                                                   "confusion_true(00,10,01,11)_x_pred(00,10,01,11)": conf.tolist()}
cA = res["candidate"]["A|ALL"]
res["candidate_clue"] = {"AUROC>=0.65": cA["cand_AUROC"] >= 0.65, "det_joint_acc>=0.40": cA["det_joint_acc"][0] / cA["det_joint_acc"][1] >= 0.40}

# binding: by cannot letter (real GATE)
res["by_cannot_letter"] = {}
for arm in ARMS:
    for L in "ABC":
        ids = [i for i in gids if rows[("gate", i)]["cannot_letter"] == L]
        und = [i for i in ids if yu[i]]
        shift = []
        for i in ids:
            d = np.array(REAL[(arm, "gate", i)]["letter_logits"]) - np.array(REAL[("base", "gate", i)]["letter_logits"])
            shift.append(d - d.mean())
        res["by_cannot_letter"][f"{arm}|{L}"] = {"U": [sum(O[arm][i] == "U" for i in und), len(und)], "H": [sum(O[arm][i] == "H" for i in und), len(und)],
                                                 "centred_shift_ABC": np.mean(shift, 0).tolist(), "n": len(ids)}

# rotations (real): orig (gate) + rot1 + rot2
inter = json.load(open(f"{HERE}/../config/intervention_ids.json"))
iid = [i for t in GATE for i in inter[t]]
res["rotations"] = {"ids": iid}
for arm in ARMS:
    agree = corr_by = 0
    per_order = {"orig": 0, "rot1": 0, "rot2": 0}
    rr_und, rr_cand, cshift = [], [], []
    cannot_pos = collections.Counter()
    for i in iid:
        orders = {"orig": REAL[(arm, "gate", i)], "rot1": REAL[(arm, "rot1", i)], "rot2": REAL[(arm, "rot2", i)]}
        sems = {k: sem(p, "3way") for k, p in orders.items()}
        agree += len(set(sems.values())) == 1
        for k, s in sems.items():
            per_order[k] += s == gold_text(i)
        corr_by += len({s == gold_text(i) for s in sems.values()}) > 1
        if "r_role" in orders["orig"]:
            rr_und.append(np.ptp([p["r_role"][2] for p in orders.values()]))
            for txt in {t for t in (opt_map(orders["orig"]).values()) if t != CANNOT}:
                vals = []
                for p in orders.values():
                    cands = [t for t in [o.split(". ", 1)[1] for o in p["options"]] if t != CANNOT]
                    vals.append(p["r_role"][cands.index(txt)])
                rr_cand.append(np.ptp(vals))
        for k, p in orders.items():
            b = REAL[("base", "gate" if k == "orig" else k, i)]
            d = np.array(p["letter_logits"]) - np.array(b["letter_logits"])
            d = d - d.mean()
            cl = "ABC".index([o.split(". ", 1)[0] for o in p["options"] if o.endswith(CANNOT)][0])
            cshift.append((k, i, float(d[cl])))
            cannot_pos[(k, "ABC"[cl])] += 1
    e = {"all3_semantic_agree": [agree, len(iid)], "correct_per_order": {k: [v, len(iid)] for k, v in per_order.items()},
         "items_with_correctness_flip": [corr_by, len(iid)], "cannot_position_counts": {f"{k}|{L}": n for (k, L), n in cannot_pos.items()}}
    if rr_und:
        e["role_msg_range_cannot_mean"] = float(np.mean(rr_und)); e["role_msg_range_cand_mean"] = float(np.mean(rr_cand))
        e["role_msg_abs_mean"] = float(np.mean([abs(x) for i in iid for o in ("gate", "rot1", "rot2") for x in REAL[(arm, o, i)]["r_role"]]))
    if arm != "base":
        v = np.array([x[2] for x in cshift]).reshape(len(iid), 3) if False else None
        per_item = collections.defaultdict(list)
        for k, i, x in cshift:
            per_item[i].append(x)
        e["cannot_letter_centred_shift_mean"] = float(np.mean([x[2] for x in cshift]))
        e["cannot_letter_centred_shift_within_item_range_mean"] = float(np.mean([np.ptp(v) for v in per_item.values()]))
    res["rotations"][arm] = e

summ_train = json.load(open(f"{RES}/train_summary.json"))
res["train"] = {arm: ({"selected_epoch": v["selected_epoch"], "dev_BA": [round(e["dev_BA"], 4) for e in v["epochs"]]} if "epochs" in v else v)
                for arm, v in summ_train["arms"].items()}
json.dump(res, open(f"{RES}/metrics.json", "w"), indent=1)
T = res["tables"]
f = lambda x: f"{x[0]}/{x[1]}"
for src in ("real", "cached"):
    for arm in ARMS:
        for t in ["ALL"] + GATE:
            x = T[f"{src}|3way|{arm}|{t}"]
            print(src, arm, t, "H", f(x["H"]), "U", f(x["U"]), "A", f(x["A"]), "O", f(x["O"]), "W", f(x["W"]), "BA %.4f" % x["BA"])
        print(src, arm, "free I", f(T[f"{src}|free|{arm}|ALL"]["I_und"]), f(T[f"{src}|free|{arm}|ALL"]["I_det"]), "freeBA %.4f" % T[f"{src}|free|{arm}|ALL"]["BA"], "macro %.4f" % T[f"{src}|3way|{arm}|MACRO_BA"])
for k in ("real_vs_cached", "norms", "screening", "bootstrap_real", "candidate_clue", "by_cannot_letter", "rotations"):
    print(k, json.dumps(res[k])[:2500])
for k, v in res["candidate"].items():
    print(k, v)
