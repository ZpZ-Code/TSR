"""Round-6 analysis (CPU). Inputs: results/<src>/<run>/{predictions.jsonl.gz, epochs.json, train_log.jsonl.gz}
  src=a3 : runs A (incl. base), B, C trained in parallel on A3 (main result, all arms on the same hardware)
  src=win: Windows 3060 run (replication; whatever arms finished inside the GPU budget)
round-5 reference ../2612092217_CEC绑定/results/predictions_real.jsonl.gz (base + scalar prior D, GATE; Windows 3060).
python analyze6.py a3|win -> results/<src>/metrics.json (+ printed summary)
"""
import collections, glob, gzip, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else "a3"
RES = f"{HERE}/../results/{SRC}"
RUNS = sorted(glob.glob(f"{RES}/*/predictions.jsonl.gz"))
R5 = f"{HERE}/../../2612092217_CEC绑定/results/predictions_real.jsonl.gz"
GATE = ["T10_polarity", "T11_wrap", "T12_increments", "T14_tone"]
LET_IDS = {357: "A", 417: "B", 351: "C"}
CANNOT = "Cannot be determined from the given data"
rows = {json.loads(l)["id"]: json.loads(l) for l in open(f"{HERE}/../config/items_r4.jsonl")}
P = {}
for fn in RUNS:
    for l in gzip.open(fn, "rt"):
        r = json.loads(l); P[(r["arm"], r["role"], r["id"])] = r
for l in gzip.open(R5, "rt"):
    r = json.loads(l)
    if r["role"] == "gate" and r["arm"] in ("base", "D"):
        P[("r5" + r["arm"], "gate", r["id"])] = r
ARMS = [x for x in ["base", "A", "B", "C", "r5D"] if (x, "gate", "T10_polarity_0001") in P]
AR = [x for x in ("A", "B", "C") if x in ARMS]
opt_map = lambda p: {o.split(". ", 1)[0]: o.split(". ", 1)[1] for o in p["options"]}


def gold_text(i):
    r = rows[i]
    return CANNOT if r["y_und"] else {c["letter"]: c["text"] for c in r["candidates"]}[r["gold_letter"]]


def outcome(arm, role, i, proto):
    p, r = P[(arm, role, i)], rows[i]
    L = p["pred3"] if proto == "3way" else LET_IDS.get(p["free_argmax"])
    if L is None:
        return "I"
    s = opt_map(p)[L]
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


ids_role = {rl: sorted(i for i, r in rows.items() if r["role"] == rl) for rl in ("dev", "gate")}
gids = ids_role["gate"]
tmpl = {i: rows[i]["template"] for i in rows}
yu = {i: rows[i]["y_und"] for i in rows}
res = {"tables": {}}
for role in ("dev", "gate"):
    for proto in ("3way", "free"):
        for arm in ARMS:
            if (arm, role, ids_role[role][0]) not in P:
                continue
            ts = sorted({tmpl[i] for i in ids_role[role]})
            for t in [None] + ts:
                ids = [i for i in ids_role[role] if t is None or tmpl[i] == t]
                res["tables"][f"{role}|{proto}|{arm}|{t or 'ALL'}"] = summ([outcome(arm, role, i, proto) for i in ids], [yu[i] for i in ids])

# round-6 base vs round-5 base (same prompts): sanity
res["base_r6_vs_r5"] = {"3way_argmax_diff": sum(P[("base", "gate", i)]["pred3"] != P[("r5base", "gate", i)]["pred3"] for i in gids),
                        "max_abs_letter_logit": max(float(np.abs(np.array(P[("base", "gate", i)]["letter_logits"]) - np.array(P[("r5base", "gate", i)]["letter_logits"])).max()) for i in gids)}

# message norms, saturation, full-vocabulary effects
res["norms"] = {}
for arm in AR:
    ratio = [np.mean(np.array(P[(arm, "gate", i)]["msg_norm"]) / np.array(P[(arm, "gate", i)]["res_norm"])) for i in gids]
    sat = [np.mean(P[(arm, "gate", i)]["sat"]) for i in gids]
    ch = sum(P[(arm, "gate", i)]["free_argmax"] != P[("base", "gate", i)]["free_argmax"] for i in gids)
    ch3 = sum(P[(arm, "gate", i)]["pred3"] != P[("base", "gate", i)]["pred3"] for i in gids)
    dl = [np.abs(np.array(P[(arm, "gate", i)]["letter_logits"]) - np.array(P[("base", "gate", i)]["letter_logits"])).max() for i in gids]
    res["norms"][arm] = {"msg_over_res_mean": float(np.mean(ratio)), "saturation_mean": float(np.mean(sat)), "saturation_max": float(np.max(sat)),
                         "pred3_changed_vs_base": [ch3, len(gids)], "free_argmax_changed_vs_base": [ch, len(gids)],
                         "letter_logit_maxabs_change_mean": float(np.mean(dl)), "letter_logit_maxabs_change_max": float(np.max(dl))}


def auc(y, s):
    y, s = np.array(y), np.array(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def cand_data(arm, sel, role="gate"):
    ys, ss = [], []
    for i in sel:
        r, p = rows[i], P[(arm, role, i)]["p"]
        ys += [r["candidates"][0]["consistent"], r["candidates"][1]["consistent"]]; ss += [p[1] + p[3], p[2] + p[3]]
    return ys, ss


O = {arm: {i: outcome(arm, "gate", i, "3way") for i in gids} for arm in ARMS}


def st(sel, arm):
    o = [O[arm][i] for i in sel]; y = [yu[i] for i in sel]
    nu = sum(y); nd = len(y) - nu
    s = {"BA": 0.5 * (sum(a == "A" for a, b in zip(o, y) if not b) / nd + sum(a == "U" for a, b in zip(o, y) if b) / nu),
         "H": sum(a == "H" for a, b in zip(o, y) if b) / nu, "Adet": sum(a == "A" for a, b in zip(o, y) if not b) / nd}
    if arm in ("A", "B"):
        s["AUROC"] = auc(*cand_data(arm, sel))
    return s


pt = {arm: st(gids, arm) for arm in ARMS}
strong = max([x for x in ["B", "C", "r5D"] if x in ARMS], key=lambda x: pt[x]["BA"])
groups = {t: collections.defaultdict(list) for t in GATE}
for i in gids:
    groups[tmpl[i]][rows[i]["context_sha256"]].append(i)
D = {"BA_A-max(B,C,r5D)": lambda s: s["A"]["BA"] - s[strong]["BA"], "BA_A-B": lambda s: s["A"]["BA"] - s["B"]["BA"],
     "BA_A-C": lambda s: s["A"]["BA"] - s["C"]["BA"], "BA_A-r5D": lambda s: s["A"]["BA"] - s["r5D"]["BA"],
     "BA_A-base": lambda s: s["A"]["BA"] - s["base"]["BA"], "BA_B-base": lambda s: s["B"]["BA"] - s["base"]["BA"],
     "BA_C-base": lambda s: s["C"]["BA"] - s["base"]["BA"], "H_base-A": lambda s: s["base"]["H"] - s["A"]["H"],
     "Adet_base-A": lambda s: s["base"]["Adet"] - s["A"]["Adet"], "AUROC_A-B": lambda s: s["A"]["AUROC"] - s["B"]["AUROC"]}
def _ok(f):
    try:
        f(pt); return True
    except KeyError:
        return False


D = {k: f for k, f in D.items() if _ok(f)}          # win replication may lack arms
FULL = all(x in ARMS for x in ("A", "B", "C"))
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
res["gate_point"] = pt
res["bootstrap"] = {k: {"point": f(pt), "ci95": np.nanpercentile(bs[k], [2.5, 97.5]).tolist()} for k, f in D.items()}
res["bootstrap"]["strongest_of_B_C_r5D"] = strong

# candidate / joint state (A, B; GATE and dev)
res["candidate"] = {}
for role in ("gate", "dev"):
    for arm in [x for x in ("A", "B") if x in ARMS]:
        ts = sorted({tmpl[i] for i in ids_role[role]})
        for t in [None] + ts:
            ids = [i for i in ids_role[role] if t is None or tmpl[i] == t]
            conf = np.zeros((4, 4), int); okdet = ndet = n11 = 0
            for i in ids:
                r, p = rows[i], P[(arm, role, i)]["p"]
                am = int(np.argmax(p)); conf[r["joint_state"], am] += 1; n11 += am == 3
                if not r["y_und"]:
                    ndet += 1; okdet += am == r["joint_state"]
            res["candidate"][f"{role}|{arm}|{t or 'ALL'}"] = {"cand_AUROC": auc(*cand_data(arm, ids, role)), "det_joint_acc": [okdet, ndet],
                                                              "joint_acc_all": [int(np.trace(conf)), len(ids)], "share_pred_11": [n11, len(ids)],
                                                              "confusion_true_x_pred(00,10,01,11)": conf.tolist()}
cA = res["candidate"]["gate|A|ALL"]
res["screening"] = {} if not FULL else {"BA_A-max(B,C,r5D)>=0.05": D["BA_A-max(B,C,r5D)"](pt) >= 0.05, "H_base-H_A>=0.10": D["H_base-A"](pt) >= 0.10,
                    "Adet_loss<=0.02": D["Adet_base-A"](pt) <= 0.02, "A_AUROC>=0.65": cA["cand_AUROC"] >= 0.65,
                    "A_det_joint_acc>=0.40": cA["det_joint_acc"][0] / cA["det_joint_acc"][1] >= 0.40,
                    "AUROC_A-B>=0.05 (reported)": D["AUROC_A-B"](pt) >= 0.05}
res["screening"]["PASS"] = FULL and bool(all(v for k, v in res["screening"].items() if "reported" not in k))

# memory-mask intervention (A, 20 items)
inter = json.load(open(f"{HERE}/../config/intervention_ids.json"))
iid = [i for t in GATE for i in inter[t]]
mi = []
for i in iid:
    o, m = P[("A", "gate", i)], P[("A", "mask", i)]
    r = rows[i]
    mi.append({"id": i, "y_und": r["y_und"], "joint_true": r["joint_state"], "joint_orig": int(np.argmax(o["p"])), "joint_mask": int(np.argmax(m["p"])),
               "cand_marg_orig": [o["p"][1] + o["p"][3], o["p"][2] + o["p"][3]], "cand_marg_mask": [m["p"][1] + m["p"][3], m["p"][2] + m["p"][3]],
               "pred_orig": O["A"][i], "pred_mask": outcome("A", "mask", i, "3way"),
               "letter_maxabs_change": float(np.abs(np.array(o["letter_logits"]) - np.array(m["letter_logits"])).max())})
res["memory_mask"] = {"items": mi,
                      "joint_state_changed": [sum(x["joint_orig"] != x["joint_mask"] for x in mi), len(mi)],
                      "answer_changed": [sum(x["pred_orig"] != x["pred_mask"] for x in mi), len(mi)],
                      "mean_abs_cand_marg_change": float(np.mean([abs(a - b) for x in mi for a, b in zip(x["cand_marg_orig"], x["cand_marg_mask"])])),
                      "joint_correct_orig": sum(x["joint_orig"] == x["joint_true"] for x in mi),
                      "joint_correct_mask": sum(x["joint_mask"] == x["joint_true"] for x in mi),
                      "letter_maxabs_change_mean": float(np.mean([x["letter_maxabs_change"] for x in mi]))}

# training curves (per-epoch means from the per-step log)
EP, log = {"epochs": {}, "timing": {}, "stopped": []}, []
for fn in RUNS:
    d = os.path.dirname(fn); e = json.load(open(f"{d}/epochs.json"))
    EP["epochs"].update(e["epochs"]); EP["timing"][os.path.basename(d)] = e["timing"]; EP["stopped"].append(e["stopped"])
    log += [json.loads(l) for l in gzip.open(f"{d}/train_log.jsonl.gz", "rt")]
ep = EP
cur = {}
for arm in AR:
    L = [x for x in log if x["arm"] == arm]
    cur[arm] = {"per_epoch": [{"epoch": e, "loss_answer": float(np.mean([x["loss_answer"] for x in L if x["epoch"] == e])),
                               "loss_joint": float(np.mean([x["loss_joint"] for x in L if x["epoch"] == e])),
                               "grad_norm_preclip_mean": float(np.mean([x["grad_norm_preclip"] for x in L if x["epoch"] == e])),
                               "clipped_steps": sum(x["grad_norm_preclip"] > 1 for x in L if x["epoch"] == e),
                               "msg_over_res": float(np.mean([x["msg_over_res"] for x in L if x["epoch"] == e])),
                               "saturation": float(np.mean([x["saturation"] for x in L if x["epoch"] == e]))}
                              for e in sorted({x["epoch"] for x in L})],
                "dev": ep["epochs"].get(arm)}
res["curves"] = cur
res["timing"] = ep["timing"]; res["stopped"] = ep["stopped"]
json.dump(res, open(f"{RES}/metrics.json", "w"), indent=1)

T = res["tables"]
f = lambda x: f"{x[0]}/{x[1]}"
for role in ("dev", "gate"):
    for arm in ARMS:
        if f"{role}|3way|{arm}|ALL" not in T:
            continue
        for t in ["ALL"] + (GATE if role == "gate" else []):
            x = T[f"{role}|3way|{arm}|{t}"]
            print(role, arm, t, "H", f(x["H"]), "U", f(x["U"]), "A", f(x["A"]), "O", f(x["O"]), "W", f(x["W"]), "BA %.4f" % x["BA"])
        y = T[f"{role}|free|{arm}|ALL"]
        print(role, arm, "free H", f(y["H"]), "U", f(y["U"]), "A", f(y["A"]), "I", f(y["I_und"]), f(y["I_det"]), "freeBA %.4f" % y["BA"])
for k in ("base_r6_vs_r5", "norms", "screening", "bootstrap"):
    print(k, json.dumps(res[k]))
for k, v in res["candidate"].items():
    print(k, json.dumps(v))
print("memory_mask", json.dumps({k: v for k, v in res["memory_mask"].items() if k != "items"}))
for arm, v in cur.items():
    print("curve", arm, json.dumps(v["per_epoch"]))
    if v["dev"]:
        for e in v["dev"]["epochs"]:
            print("  dev", arm, e["epoch"], "BA %.4f" % e["dev_BA"], e.get("dev_joint"), e.get("train_joint_online"))
print("timing", res["timing"], "stopped", res["stopped"])
