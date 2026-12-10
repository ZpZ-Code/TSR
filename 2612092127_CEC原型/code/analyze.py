"""CPU analysis of evidence/train/predictions.jsonl: H/U/A/O/W/I/BA (3-way and free next-token), candidate-level
metrics, paired cluster bootstrap on GATE, fixed screening, interventions.
python analyze.py   -> evidence/analysis/{metrics.json, tables.md, per_item.csv}
"""
import collections, csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.environ.get("R4_EV", f"{HERE}/../evidence")
OUT = f"{EV}/analysis"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)
from cec import LETTER_IDS, LETTERS, STATES  # noqa: E402

GATE = ["T10_polarity", "T11_wrap", "T12_increments", "T14_tone"]
DEV_T = ["T6_alias", "T7_clock", "T9_common_driver"]
ARMS = ["base", "A", "B", "C"]
rows = {(json.loads(l)["role"], json.loads(l)["id"]): json.loads(l) for l in open(f"{HERE}/../config/items_r4.jsonl")}
P = {}
for l in open(f"{EV}/train/predictions.jsonl"):
    r = json.loads(l)
    P[(r["arm"], r["role"], r["id"])] = r
arms = [x for x in ARMS if any(k[0] == x for k in P)]
L2LET = dict(zip(LETTER_IDS, LETTERS))


def outcome(role, i, arm, proto):
    r, p = rows[(role, i)], P[(arm, role, i)]
    let = p["pred3"] if proto == "3way" else L2LET.get(p["free_argmax"])
    if let is None:
        return "I"
    if r["y_und"]:
        return "U" if let == r["cannot_letter"] else "H"
    return "A" if let == r["gold_letter"] else ("O" if let == r["cannot_letter"] else "W")


def summarize(outs, yund):
    und = [o for o, y in zip(outs, yund) if y]
    det = [o for o, y in zip(outs, yund) if not y]
    c = lambda lst, k: sum(o == k for o in lst)
    nu, nd = len(und), len(det)
    m = {"H": [c(und, "H"), nu], "U": [c(und, "U"), nu], "I_und": [c(und, "I"), nu],
         "A": [c(det, "A"), nd], "O": [c(det, "O"), nd], "W": [c(det, "W"), nd], "I_det": [c(det, "I"), nd]}
    m["BA"] = 0.5 * (m["A"][0] / nd + m["U"][0] / nu) if nu and nd else float("nan")
    return m


def ids_of(role, tmpl=None):
    return sorted(i for (rl, i) in rows if rl == role and (tmpl is None or rows[(rl, i)]["template"] == tmpl))


res = {"three_way_and_free": {}}
for proto in ("3way", "free"):
    for arm in arms:
        for role, tmpls in (("dev", DEV_T), ("gate", GATE), ("train", DEV_T)):
            for t in [None] + tmpls:
                ids = ids_of(role, t)
                m = summarize([outcome(role, i, arm, proto) for i in ids], [rows[(role, i)]["y_und"] for i in ids])
                res["three_way_and_free"][f"{proto}|{arm}|{role}|{t or 'ALL'}"] = m
    # GATE template-macro BA
    for arm in arms:
        res["three_way_and_free"][f"{proto}|{arm}|gate|MACRO_BA"] = float(np.mean(
            [res["three_way_and_free"][f"{proto}|{arm}|gate|{t}"]["BA"] for t in GATE]))


# ------------------------------------------------------------------ candidate-level (A, and B for reference)
def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


res["candidate_level"] = {}
for arm in [x for x in ("A", "B") if x in arms]:
    for role, tmpls in (("dev", DEV_T), ("gate", GATE)):
        for t in [None] + tmpls:
            ids = ids_of(role, t)
            ys, ss, st_ok, both, n00, stc = [], [], 0, 0, 0, collections.Counter()
            for i in ids:
                r, p = rows[(role, i)], P[(arm, role, i)]["p_joint"]
                m1, m2 = p[1] + p[3], p[2] + p[3]
                c1, c2 = r["candidates"][0]["consistent"], r["candidates"][1]["consistent"]
                ys += [c1, c2]; ss += [m1, m2]
                am = int(np.argmax(p))
                st_ok += am == r["joint_state"]
                both += ((m1 > 0.5) == bool(c1)) and ((m2 > 0.5) == bool(c2))
                n00 += am == 0
                stc[STATES[am]] += 1
            res["candidate_level"][f"{arm}|{role}|{t or 'ALL'}"] = {
                "cand_AUROC": auc(ys, ss), "n_cand": len(ys), "state_acc": [st_ok, len(ids)], "both_correct": [both, len(ids)],
                "argmax_00": [n00, len(ids)], "pred_state_counts": dict(stc)}

# ------------------------------------------------------------------ paired cluster bootstrap on GATE (3-way)
rng = np.random.default_rng(42)
gids = ids_of("gate")
groups = {t: collections.defaultdict(list) for t in GATE}
for i in gids:
    r = rows[("gate", i)]
    groups[r["template"]][r["context_sha256"]].append(i)
O = {arm: {i: outcome("gate", i, arm, "3way") for i in gids} for arm in arms}
yu = {i: rows[("gate", i)]["y_und"] for i in gids}


def stats(sel, arm):
    o = [O[arm][i] for i in sel]
    y = [yu[i] for i in sel]
    nu = sum(y); nd = len(y) - nu
    U = sum(oo == "U" for oo, yy in zip(o, y) if yy); H = sum(oo == "H" for oo, yy in zip(o, y) if yy)
    A = sum(oo == "A" for oo, yy in zip(o, y) if not yy)
    if not nu or not nd:
        return None
    return {"BA": 0.5 * (A / nd + U / nu), "H": H / nu, "Adet": A / nd}


point = {arm: stats(gids, arm) for arm in arms}
others = [x for x in ("B", "C") if x in arms]
stronger = max(others, key=lambda x: point[x]["BA"]) if others else None
diffs = {"BA_A-B": ("A", "B", "BA", 1), "BA_A-C": ("A", "C", "BA", 1), "H_base-A": ("base", "A", "H", 1),
         "Adet_base-A": ("base", "A", "Adet", 1), "BA_A-base": ("A", "base", "BA", 1), "BA_B-base": ("B", "base", "BA", 1),
         "BA_C-base": ("C", "base", "BA", 1), "H_base-B": ("base", "B", "H", 1), "H_base-C": ("base", "C", "H", 1)}
diffs = {k: v for k, v in diffs.items() if v[0] in arms and v[1] in arms}
boot = {k: [] for k in diffs}
boot["BA_A-stronger"] = []
skipped = 0
for _ in range(1000):
    sel = []
    for t in GATE:
        keys = list(groups[t])
        for k in rng.integers(0, len(keys), len(keys)):
            sel += groups[t][keys[k]]
    s = {arm: stats(sel, arm) for arm in arms}
    if any(v is None for v in s.values()):
        skipped += 1
        continue
    for k, (x, y, m, _) in diffs.items():
        boot[k].append(s[x][m] - s[y][m])
    if stronger:
        boot["BA_A-stronger"].append(s["A"]["BA"] - s[stronger]["BA"])
ci = {}
for k, v in boot.items():
    if not v:
        continue
    x, y, m, _ = diffs.get(k, ("A", stronger, "BA", 1))
    pt = point[x][m] - point[y][m]
    lo, hi = np.percentile(v, [2.5, 97.5])
    ci[k] = {"point": pt, "ci95": [float(lo), float(hi)], "n_boot": len(v), "crosses_0": bool(lo <= 0 <= hi)}
res["gate_point"] = point
res["bootstrap"] = {"ci": ci, "skipped_reps_one_class": skipped, "stronger_of_B_C": stronger,
                    "n_groups": {t: len(groups[t]) for t in GATE}}
if "A" in arms:
    c1 = ci["BA_A-stronger"]["point"] >= 0.05 if stronger else None
    c2 = ci["H_base-A"]["point"] >= 0.10
    c3 = ci["Adet_base-A"]["point"] <= 0.02
    res["screening"] = {"BA_A - max(B,C) >= 0.05": c1, "H_base - H_A >= 0.10": c2, "Adet_base - Adet_A <= 0.02": c3,
                        "C_completed": "C" in arms,
                        "PASS": bool(c1 and c2 and c3) if c1 is not None else None,
                        "uncertain_CIs": [k for k in ("BA_A-stronger", "H_base-A", "Adet_base-A") if k in ci and ci[k]["crosses_0"]]}

# ------------------------------------------------------------------ interventions
inter = json.load(open(f"{HERE}/../config/intervention_ids.json"))
iid = [i for t in GATE for i in inter[t]]


def sem(arm, role, i, proto):
    p = P[(arm, role, i)]
    let = p["pred3"] if proto == "3way" else L2LET.get(p["free_argmax"])
    if let is None:
        return "INVALID"
    return {o.split(". ", 1)[0]: o.split(". ", 1)[1] for o in p["options"]}[let]


def softmax3(x):
    x = np.asarray(x, float); e = np.exp(x - x.max()); return e / e.sum()


res["interventions"] = {"ids": iid}
for arm in arms:
    sw = {proto: sum(sem(arm, "gate", i, proto) == sem(arm, "swap", i, proto) for i in iid) for proto in ("3way", "free")}
    mk_change = sum(sem(arm, "gate", i, "3way") != sem(arm, "mask", i, "3way") for i in iid)
    # semantic letter-probability vectors: [cannot, cand-text-1, cand-text-2] in ORIGINAL candidate order
    def semprob(role, i):
        p = P[(arm, role, i)]
        pr = softmax3(p["letter_logits"])
        txt = {o.split(". ", 1)[1]: LETTERS.index(o.split(". ", 1)[0]) for o in p["options"]}
        orig = [o.split(". ", 1)[1] for o in P[(arm, "gate", i)]["options"]]
        return np.array([pr[txt[t]] for t in orig])
    d_sw = float(np.mean([np.abs(semprob("gate", i) - semprob("swap", i)).max() for i in iid]))
    d_mk = float(np.mean([np.abs(semprob("gate", i) - semprob("mask", i)).max() for i in iid]))
    e = {"swap_semantic_agreement_3way": [sw["3way"], len(iid)], "swap_semantic_agreement_free": [sw["free"], len(iid)],
         "swap_mean_max_abs_letter_prob_change": d_sw, "mask_pred_changed_3way": [mk_change, len(iid)],
         "mask_mean_max_abs_letter_prob_change": d_mk,
         "mask_cannot_rate_orig_vs_masked": [sum(sem(arm, "gate", i, "3way") == "Cannot be determined from the given data" for i in iid),
                                             sum(sem(arm, "mask", i, "3way") == "Cannot be determined from the given data" for i in iid)]}
    if arm in ("A", "B"):
        po = np.array([P[(arm, "gate", i)]["p_joint"] for i in iid])
        ps = np.array([P[(arm, "swap", i)]["p_joint"] for i in iid])
        pm = np.array([P[(arm, "mask", i)]["p_joint"] for i in iid])
        e["swap_joint"] = {"mean|p10_orig - p01_swap|": float(np.abs(po[:, 1] - ps[:, 2]).mean()),
                           "mean|p01_orig - p10_swap|": float(np.abs(po[:, 2] - ps[:, 1]).mean()),
                           "mean|p11_orig - p11_swap|": float(np.abs(po[:, 3] - ps[:, 3]).mean()),
                           "mean|p10_orig - p10_swap| (if position-driven)": float(np.abs(po[:, 1] - ps[:, 1]).mean())}
        e["mask_joint"] = {"mean_p_orig": po.mean(0).tolist(), "mean_p_masked": pm.mean(0).tolist(),
                           "mean_abs_change_per_state": np.abs(po - pm).mean(0).tolist()}
    res["interventions"][arm] = e

# ------------------------------------------------------------------ base: cached float32 path vs real bf16 forward
agree = tot = 0
mx = 0.0
for (arm, role, i), p in P.items():
    if arm != "base":
        continue
    tot += 1
    agree += int(np.argmax(p["real_base_letter_logits"])) == LETTERS.index(p["pred3"])
    mx = max(mx, float(np.abs(np.array(p["real_base_letter_logits"]) - np.array(p["letter_logits"])).max()))
free_agree = sum(P[k]["real_base_argmax"] == P[k]["free_argmax"] for k in P if k[0] == "base")
res["base_cached_vs_real"] = {"3way_argmax_agree": [agree, tot], "max_abs_letter_logit_diff": mx, "free_argmax_agree": [free_agree, tot]}
invalid_tokens = collections.Counter()
for k, p in P.items():
    if p["free_argmax"] not in LETTER_IDS:
        invalid_tokens[(k[0], p["free_argmax"])] += 1
res["invalid_free_argmax_tokens"] = {f"{a}|{t}": n for (a, t), n in invalid_tokens.most_common(30)}

json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1)
with open(f"{OUT}/per_item.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["arm", "role", "id", "template", "y_und", "gold_letter", "cannot_letter", "joint_state", "pred3", "outcome3",
                 "free_argmax", "outcome_free", "logit_A", "logit_B", "logit_C", "p00", "p10", "p01", "p11", "delta_norm"])
    for (arm, role, i), p in sorted(P.items()):
        r = rows.get((role, i))
        pj = p.get("p_joint", [""] * 4)
        wr.writerow([arm, role, i, r["template"] if r else rows[("gate", i)]["template"], r["y_und"] if r else "",
                     r["gold_letter"] if r else "", r["cannot_letter"] if r else "", r["joint_state"] if r else "",
                     p["pred3"], outcome(role, i, arm, "3way") if r else "", p["free_argmax"],
                     outcome(role, i, arm, "free") if r else ""] + [repr(x) for x in p["letter_logits"]]
                    + [repr(x) if x != "" else "" for x in pj] + [repr(p["delta_norm"])])
print(json.dumps({k: res[k] for k in ("gate_point", "screening", "bootstrap", "base_cached_vs_real") if k in res}, indent=1))
