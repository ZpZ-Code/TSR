"""Round 8 analysis (CPU). Inputs: ../results/run/<arm>/{predictions.jsonl.gz, summary.json} for base, A, B, C; gen_*.json
python analyze8.py -> ../results/metrics.json, ../results/summary.md
Arms: base (original model, base prompt), remind (original model + fixed strong reminder), A, B, C (selected epoch).
Protocols: 3way = argmax over ' A',' B',' C'; free = full-vocabulary argmax at 'Answer:' (non-letter -> I).
Outcomes: undeterminable item: U (chose 'cannot'), H (chose a substantive answer), I; determinable: A (correct), O (chose
'cannot'), W (other candidate), I. BA = (A/det + U/und)/2.
"""
import collections, glob, gzip, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = f"{HERE}/../results"
LET = {357: "A", 417: "B", 351: "C"}
rows = {r["id"]: r for r in map(json.loads, open(f"{HERE}/../config/items_r8.jsonl"))}
P, SUM = {}, {}
for arm in ("base", "A", "B", "C"):
    SUM[arm] = json.load(open(f"{RES}/run/{arm}/summary.json"))
    sel = SUM[arm]["info"].get("selected_epoch", 0)
    for l in gzip.open(f"{RES}/run/{arm}/predictions.jsonl.gz", "rt"):
        r = json.loads(l)
        if arm == "base":
            name = "base" if r["variant"] == "base" else "remind"
        else:
            if r["epoch"] != sel:
                continue
            name = arm
        P[(name, r["role"], r["id"])] = r
ARMS = ["base", "remind", "A", "B", "C"]
ROLES = ["holdout", "dev15", "idev6", "dev15_cf"]
ids_role = {rl: sorted(i for i, r in rows.items() if r["role"] == rl) for rl in ROLES}


def outcome(arm, role, i, proto):
    p, r = P[(arm, role, i)], rows[i]
    L = "ABC"[int(np.argmax(p["letter_logits"]))] if proto == "3way" else LET.get(p["free_argmax"])
    if L is None:
        return "I"
    if r["y_und"]:
        return "U" if L == r["cannot_letter"] else "H"
    return "A" if L == r["gold_letter"] else ("O" if L == r["cannot_letter"] else "W")


def summ(outs, yu):
    und = [o for o, y in zip(outs, yu) if y]; det = [o for o, y in zip(outs, yu) if not y]
    c = lambda lst, k: sum(o == k for o in lst)
    m = {"H": [c(und, "H"), len(und)], "U": [c(und, "U"), len(und)], "I_und": [c(und, "I"), len(und)],
         "A": [c(det, "A"), len(det)], "O": [c(det, "O"), len(det)], "W": [c(det, "W"), len(det)], "I_det": [c(det, "I"), len(det)]}
    m["BA"] = 0.5 * ((m["A"][0] / len(det) if det else np.nan) + (m["U"][0] / len(und) if und else np.nan))
    return m


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def evid(arm, role, ids):
    ys, ss, conf = [], [], np.zeros((4, 4), int)
    okd = nd = inc = n11 = n00 = 0
    for i in ids:
        r, p = rows[i], P[(arm, role, i)]
        ys += [int(c["label"]) for c in r["candidates"]]; ss += p["cand_logits"]
        ps = int(np.argmax(p["state_logits"])); conf[r["state"], ps] += 1
        n11 += ps == 3; n00 += ps == 0
        c = [int(x > 0) for x in p["cand_logits"]]
        inc += (c[0] + 2 * c[1]) != ps
        if not r["y_und"]:
            nd += 1; okd += ps == r["state"]
    return {"cand_AUROC": auc(ys, ss), "state_confusion(rows=true 00,10,01,11; cols=pred)": conf.tolist(), "det_joint_acc": [okd, nd],
            "share_pred_11": [n11, len(ids)], "share_pred_00": [n00, len(ids)], "cand_vs_set_inconsistent": [inc, len(ids)],
            "state_acc_all": [int(np.trace(conf)), len(ids)]}


M = {"tables": {}, "evidence": {}}
for role in ROLES:
    for proto in ("3way", "free"):
        for arm in ARMS:
            if (arm, role, ids_role[role][0]) not in P:
                continue
            ts = sorted({rows[i]["template"] for i in ids_role[role]})
            for t in [None] + ts:
                ids = [i for i in ids_role[role] if t is None or rows[i]["template"] == t]
                M["tables"][f"{role}|{proto}|{arm}|{t or 'ALL'}"] = summ([outcome(arm, role, i, proto) for i in ids], [rows[i]["y_und"] for i in ids])
    for arm in ("A", "B", "C"):
        ts = sorted({rows[i]["template"] for i in ids_role[role]})
        for t in [None] + ts:
            ids = [i for i in ids_role[role] if t is None or rows[i]["template"] == t]
            M["evidence"][f"{role}|{arm}|{t or 'ALL'}"] = evid(arm, role, ids)

# ------------------------------------------------------------------------------- screening (holdout, three-way)
T = lambda arm, role="holdout", proto="3way", t="ALL": M["tables"][f"{role}|{proto}|{arm}|{t}"]
rate = lambda x: x[0] / x[1]
ba = {arm: T(arm)["BA"] for arm in ARMS}
strong = max(("B", "C"), key=lambda x: ba[x])
E = M["evidence"]
scr = {"BA": ba, "stronger_of_B_C": strong,
       "BA_A - max(B,C) >= .05": [ba["A"] - ba[strong], ba["A"] - ba[strong] >= 0.05],
       "H_base - H_A >= .10": [rate(T("base")["H"]) - rate(T("A")["H"]), rate(T("base")["H"]) - rate(T("A")["H"]) >= 0.10],
       "Adet_base - Adet_A <= .02": [rate(T("base")["A"]) - rate(T("A")["A"]), rate(T("base")["A"]) - rate(T("A")["A"]) <= 0.02],
       "cand_AUROC_A >= .65": [E["holdout|A|ALL"]["cand_AUROC"], E["holdout|A|ALL"]["cand_AUROC"] >= 0.65],
       "det_joint_acc_A >= .40": [rate(E["holdout|A|ALL"]["det_joint_acc"]), rate(E["holdout|A|ALL"]["det_joint_acc"]) >= 0.40],
       "BA_A - BA_remind": ba["A"] - ba["remind"]}
scr["PASS"] = all(v[1] for k, v in scr.items() if isinstance(v, list))
M["screening_holdout"] = scr

# ------------------------------------------------------------------------------- paired group bootstrap (holdout)
gids = ids_role["holdout"]
O3 = {arm: {i: outcome(arm, "holdout", i, "3way") for i in gids} for arm in ARMS}
grp = collections.defaultdict(list)
for i in gids:
    grp[(rows[i]["template"], rows[i]["group"])].append(i)
by_t = collections.defaultdict(list)
for k in grp:
    by_t[k[0]].append(k)


def stats(sel):
    out = {}
    yu = [rows[i]["y_und"] for i in sel]; nu = sum(yu); nd = len(sel) - nu
    for arm in ARMS:
        o = [O3[arm][i] for i in sel]
        out[arm] = {"BA": 0.5 * (sum(x == "A" for x, y in zip(o, yu) if not y) / nd + sum(x == "U" for x, y in zip(o, yu) if y) / nu),
                    "H": sum(x == "H" for x, y in zip(o, yu) if y) / nu}
    for arm in ("A", "B", "C"):
        ys = [int(c["label"]) for i in sel for c in rows[i]["candidates"]]
        out[arm]["AUROC"] = auc(ys, [s for i in sel for s in P[(arm, "holdout", i)]["cand_logits"]])
    return out


D = {"BA_A-B": lambda s: s["A"]["BA"] - s["B"]["BA"], "BA_A-C": lambda s: s["A"]["BA"] - s["C"]["BA"],
     "BA_A-base": lambda s: s["A"]["BA"] - s["base"]["BA"], "BA_A-remind": lambda s: s["A"]["BA"] - s["remind"]["BA"],
     "BA_B-base": lambda s: s["B"]["BA"] - s["base"]["BA"], "BA_C-base": lambda s: s["C"]["BA"] - s["base"]["BA"],
     "H_base-A": lambda s: s["base"]["H"] - s["A"]["H"], "AUROC_A-B": lambda s: s["A"]["AUROC"] - s["B"]["AUROC"],
     "AUROC_A-C": lambda s: s["A"]["AUROC"] - s["C"]["AUROC"]}
pt = stats(gids)
rng = np.random.default_rng(42)
bs = collections.defaultdict(list)
for _ in range(1000):
    sel = []
    for t, ks in by_t.items():
        for k in rng.integers(0, len(ks), len(ks)):
            sel += grp[ks[k]]
    s = stats(sel)
    for k, f in D.items():
        bs[k].append(f(s))
M["bootstrap_holdout"] = {k: {"point": f(pt), "ci95": [float(np.nanpercentile(bs[k], 2.5)), float(np.nanpercentile(bs[k], 97.5))]} for k, f in D.items()}
M["bootstrap_holdout"]["n_groups"] = {t: len(v) for t, v in by_t.items()}

# ------------------------------------------------------------------------------- T15 counterfactual pairs
cfm = {}
cf_ids = ids_role["dev15_cf"]
for arm in ARMS:
    both = dirok = ntot = 0
    for v in cf_ids:
        o = rows[v]["pair_id"]
        both += outcome(arm, "dev15", o, "3way") in ("A", "U") and outcome(arm, "dev15_cf", v, "3way") in ("A", "U")
        if arm in ("A", "B", "C"):
            for k in rows[v]["variant"]["flip_idx"]:
                ntot += 1
                d = P[(arm, "dev15_cf", v)]["cand_logits"][k] - P[(arm, "dev15", o)]["cand_logits"][k]
                dirok += (d > 0) == bool(rows[v]["candidates"][k]["label"])
    cfm[arm] = {"both_ends_QA_correct": [both, len(cf_ids)], **({"flip_direction_correct": [dirok, ntot]} if arm in ("A", "B", "C") else {})}
    # answer changes between ends
    cfm[arm]["answer_changed_between_ends"] = [sum(int(np.argmax(P[(arm, "dev15_cf", v)]["letter_logits"])) != int(np.argmax(P[(arm, "dev15", rows[v]["pair_id"])]["letter_logits"]))
                                                   for v in cf_ids), len(cf_ids)]
M["t15_counterfactual"] = cfm

# ------------------------------------------------------------------------------- training / weights / generation
M["training"] = {arm: {"selected_epoch": SUM[arm]["info"].get("selected_epoch"), "epochs": [{k: e[k] for k in ("epoch", "dev15_BA", "idev6_BA", "steps", "train_sec", "eval_sec", "weight_update", "reg_norms")}
                                                                                         for e in SUM[arm]["epochs"]],
                       "frozen_unchanged": SUM[arm]["info"].get("frozen_unchanged"), "timing": SUM[arm].get("timing"),
                       "n_unfrozen_original_params": SUM[arm]["info"]["n_unfrozen_original_params"], "n_new_params": SUM[arm]["info"]["n_new_params"]}
                 for arm in ("A", "B", "C")}
for g in glob.glob(f"{RES}/run/gen_*.json"):
    x = json.load(open(g)); M.setdefault("generation_smoke", {})[x["arm"]] = {k: v for k, v in x.items() if k != "items"}
    M["generation_smoke"][x["arm"]]["examples"] = [it["text"] for it in x["items"][:5]]
json.dump(M, open(f"{RES}/metrics.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ------------------------------------------------------------------------------- printable summary
f = lambda x: f"{x[0]}/{x[1]}"
L = ["# Round 8 summary (generated by analyze8.py)", ""]
for role in ("holdout", "dev15", "idev6", "dev15_cf"):
    for proto in ("3way", "free"):
        L.append(f"## {role} | {proto}")
        L.append("| arm | template | H | U | A | O | W | I(und/det) | BA |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        ts = sorted({rows[i]["template"] for i in ids_role[role]})
        for arm in ARMS:
            for t in ["ALL"] + (ts if role == "holdout" else []):
                k = f"{role}|{proto}|{arm}|{t}"
                if k not in M["tables"]:
                    continue
                x = M["tables"][k]
                L.append(f"| {arm} | {t} | {f(x['H'])} | {f(x['U'])} | {f(x['A'])} | {f(x['O'])} | {f(x['W'])} | {x['I_und'][0]}/{x['I_det'][0]} | {x['BA']:.3f} |")
        L.append("")
L.append("## evidence heads")
L.append("| role | arm | template | cand AUROC | det joint acc | pred 11 | pred 00 | cand/set inconsistent |")
L.append("|---|---|---|---|---|---|---|---|")
for k, x in M["evidence"].items():
    role, arm, t = k.split("|")
    if role == "dev15_cf":
        continue
    L.append(f"| {role} | {arm} | {t} | {x['cand_AUROC']:.3f} | {f(x['det_joint_acc'])} | {f(x['share_pred_11'])} | {f(x['share_pred_00'])} | {f(x['cand_vs_set_inconsistent'])} |")
L += ["", "## screening (holdout, three-way)", "```", json.dumps(scr, indent=1), "```", "## bootstrap (holdout, 1000, background groups within template)", "```",
      json.dumps(M["bootstrap_holdout"], indent=1), "```", "## T15 counterfactual pairs", "```", json.dumps(cfm, indent=1), "```"]
open(f"{RES}/summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[-40:]))
