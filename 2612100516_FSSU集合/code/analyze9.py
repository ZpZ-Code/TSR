"""Round 9 analysis (CPU). Inputs ../results/run/<arm>/{predictions.jsonl.gz, summary.json}.  -> ../results/metrics.json, summary.md
Outcomes (as rounds 6-8): und item (class both): U / H / I; det item: A (correct) / O (chose cannot) / W (other side) / I.
Free protocol: full-vocabulary argmax at 'Answer:' (' A',' B',' C' only, else I).
Interval diagnostics (A/B only, never used to answer): local / global endpoint MAE, predicted empty sets (L > U), state derived
from the predicted interval (le consistent <=> L <= tau, gt consistent <=> U > tau), under-coverage (L > L* + .03 or U < U* - .03),
over-wide (L < L* - .03 or U > U* + .03), disagreement between the derived state and the native QA answer.
"""
import collections, gzip, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = f"{HERE}/../results"
LET = {357: "A", 417: "B", 351: "C"}
TOL = 0.03
rows = {r["id"]: r for r in map(json.loads, open(f"{HERE}/../config/items_r9.jsonl"))}
P, SUM = {}, {}
for arm in ("base", "A", "B", "C"):
    SUM[arm] = json.load(open(f"{RES}/run/{arm}/summary.json"))
    sel = SUM[arm]["info"].get("selected_epoch", 0)
    for l in gzip.open(f"{RES}/run/{arm}/predictions.jsonl.gz", "rt"):
        r = json.loads(l)
        if arm == "base":
            P[("base" if r["variant"] == "base" else "remind", r["split"], r["id"], 0)] = r
        else:
            P[(arm, r["split"], r["id"], r["epoch"])] = r
            if r["epoch"] == sel:
                P[(arm, r["split"], r["id"], "sel")] = r
for k in [k for k in P if k[0] in ("base", "remind")]:
    P[(k[0], k[1], k[2], "sel")] = P[k]
ARMS = ["base", "remind", "A", "B", "C"]
ids_s = {s: [i for i, r in rows.items() if r["split"] == s] for s in ("dev", "holdout")}
CLS = {"le_only": "le", "gt_only": "gt", "both": "cannot"}


def letter(p, proto):
    return "ABC"[int(np.argmax(p["letter_logits"]))] if proto == "3way" else LET.get(p["free_argmax"])


def outcome(arm, split, i, proto, ep="sel"):
    p, r = P[(arm, split, i, ep)], rows[i]
    L = letter(p, proto)
    if L is None:
        return "I"
    if r["y_und"]:
        return "U" if L == r["cannot_letter"] else "H"
    return "A" if L == r["gold_letter"] else ("O" if L == r["cannot_letter"] else "W")


def qa(arm, split, ids, proto="3way", ep="sel"):
    o = {i: outcome(arm, split, i, proto, ep) for i in ids}
    und = [o[i] for i in ids if rows[i]["y_und"]]; det = [o[i] for i in ids if not rows[i]["y_und"]]
    c = lambda lst, k: sum(x == k for x in lst)
    m = {"H": [c(und, "H"), len(und)], "U": [c(und, "U"), len(und)], "I_und": [c(und, "I"), len(und)], "A": [c(det, "A"), len(det)],
         "O": [c(det, "O"), len(det)], "W": [c(det, "W"), len(det)], "I_det": [c(det, "I"), len(det)]}
    m["BA"] = 0.5 * (m["A"][0] / len(det) + m["U"][0] / len(und))
    m["by_class_correct"] = {cl: [sum(o[i] in ("A", "U") for i in ids if rows[i]["class"] == cl), sum(rows[i]["class"] == cl for i in ids)] for cl in CLS}
    gs = collections.defaultdict(list)
    for i in ids:
        gs[rows[i]["group"]].append(o[i] in ("A", "U"))
    m["group_all3_correct"] = [sum(all(v) for v in gs.values()), len(gs)]
    m["group_pred_distribution"] = dict(collections.Counter("".join(sorted(letter(P[(arm, split, i, ep)], "3way") == rows[i]["cannot_letter"] and "c" or "s" for i in [x for x in ids if rows[x]["group"] == g])) for g in gs))
    return m


def interval(arm, split, ids, ep="sel"):
    le = ge = 0; mae_l, mae_g = [], []
    emp = der_ok = und_cov = over = dis = inval = 0
    for i in ids:
        p, r = P[(arm, split, i, ep)], rows[i]
        t = r["truth"]; tau = r["tau"]
        mae_l += list(np.abs(np.array(p["l"]) - t["l"])) + list(np.abs(np.array(p["u"]) - t["u"]))
        mae_g += [abs(p["L"] - t["L"]), abs(p["U"] - t["U"])]
        emp += p["L"] > p["U"]
        cle, cgt = p["L"] <= tau, p["U"] > tau
        d = "both" if (cle and cgt) else ("le_only" if cle else ("gt_only" if cgt else "none"))
        inval += d == "none"; der_ok += d == r["class"]
        und_cov += (p["L"] > t["L"] + TOL) or (p["U"] < t["U"] - TOL)
        over += (p["L"] < t["L"] - TOL) or (p["U"] > t["U"] + TOL)
        qa_l = letter(p, "3way")
        qa_state = "both" if qa_l == r["cannot_letter"] else ("le_only" if qa_l == r["letter_of"]["le"] else "gt_only")
        dis += qa_state != d
    n = len(ids)
    return {"local_MAE": float(np.mean(mae_l)), "global_MAE": float(np.mean(mae_g)), "pred_empty": [int(emp), n],
            "derived_state_acc": [int(der_ok), n], "derived_none": [int(inval), n], "under_coverage": [int(und_cov), n],
            "over_wide": [int(over), n], "derived_vs_QA_disagree": [int(dis), n]}


M = {"qa": {}, "interval": {}}
for split in ("dev", "holdout"):
    for proto in ("3way", "free"):
        for arm in ARMS:
            M["qa"][f"{split}|{proto}|{arm}"] = qa(arm, split, ids_s[split], proto)
            if split == "dev":
                for cell in ("FF", "VF", "FV"):
                    M["qa"][f"dev|{proto}|{arm}|{cell}"] = qa(arm, split, [i for i in ids_s["dev"] if rows[i]["cell"] == cell], proto)
    for arm in ("A", "B"):
        M["interval"][f"{split}|{arm}"] = interval(arm, split, ids_s[split])
# per-epoch dev (A/B/C)
M["dev_by_epoch"] = {}
for arm in ("A", "B", "C"):
    for e in SUM[arm]["epochs"]:
        k = e["epoch"]
        M["dev_by_epoch"][f"{arm}|ep{k}"] = {"BA": qa(arm, "dev", ids_s["dev"], "3way", k)["BA"], "qualified": e["qualified"],
                                            **({"interval": interval(arm, "dev", ids_s["dev"], k)} if arm in ("A", "B") else {})}

# gates (holdout, A, three-way)
Q = lambda arm: M["qa"][f"holdout|3way|{arm}"]
rate = lambda x: x[0] / x[1]
ba = {a: Q(a)["BA"] for a in ARMS}
Hb, HA = rate(Q("base")["H"]), rate(Q("A")["H"])
IA = M["interval"]["holdout|A"]
g = {"BA_A >= .80": [ba["A"], ba["A"] >= 0.80],
     "BA_A - max(B,C) >= .05": [ba["A"] - max(ba["B"], ba["C"]), ba["A"] - max(ba["B"], ba["C"]) >= 0.05],
     "Adet loss vs base <= .02": [rate(Q("base")["A"]) - rate(Q("A")["A"]), rate(Q("base")["A"]) - rate(Q("A")["A"]) <= 0.02],
     ("H drop >= .10 (base H >= .10)" if Hb >= 0.10 else "H not increased"): [Hb - HA, (Hb - HA >= 0.10) if Hb >= 0.10 else HA <= Hb],
     "global MAE_A <= .10": [IA["global_MAE"], IA["global_MAE"] <= 0.10],
     "derived state acc_A >= .80": [rate(IA["derived_state_acc"]), rate(IA["derived_state_acc"]) >= 0.80],
     "group all-3 A - B >= .10": [rate(Q("A")["group_all3_correct"]) - rate(Q("B")["group_all3_correct"]),
                                 rate(Q("A")["group_all3_correct"]) - rate(Q("B")["group_all3_correct"]) >= 0.10]}
g["PASS"] = all(v[1] for v in g.values())
g["selected"] = {a: {"epoch": SUM[a]["info"]["selected_epoch"], "qualified": SUM[a]["info"]["qualified"]} for a in ("A", "B", "C")}
M["gates_holdout"] = g

# paired group bootstrap (holdout)
gids = sorted({rows[i]["group"] for i in ids_s["holdout"]})
mem = collections.defaultdict(list)
for i in ids_s["holdout"]:
    mem[rows[i]["group"]].append(i)
O = {a: {i: outcome(a, "holdout", i, "3way") for i in ids_s["holdout"]} for a in ARMS}
DER = {}
for a in ("A", "B"):
    for i in ids_s["holdout"]:
        p, r = P[(a, "holdout", i, "sel")], rows[i]
        cle, cgt = p["L"] <= r["tau"], p["U"] > r["tau"]
        DER[(a, i)] = ("both" if (cle and cgt) else ("le_only" if cle else ("gt_only" if cgt else "none"))) == r["class"]


def st(gl):
    ids = [i for gg in gl for i in mem[gg]]
    out = {}
    for a in ARMS:
        det = [O[a][i] for i in ids if not rows[i]["y_und"]]; und = [O[a][i] for i in ids if rows[i]["y_und"]]
        out[a] = {"BA": 0.5 * (det.count("A") / len(det) + und.count("U") / len(und)),
                  "all3": np.mean([all(O[a][i] in ("A", "U") for i in mem[gg]) for gg in gl])}
    for a in ("A", "B"):
        out[a]["der"] = np.mean([DER[(a, i)] for i in ids])
    return out


D = {"BA_A-B": lambda s: s["A"]["BA"] - s["B"]["BA"], "BA_A-C": lambda s: s["A"]["BA"] - s["C"]["BA"], "BA_A-base": lambda s: s["A"]["BA"] - s["base"]["BA"],
     "BA_A-remind": lambda s: s["A"]["BA"] - s["remind"]["BA"], "BA_B-C": lambda s: s["B"]["BA"] - s["C"]["BA"],
     "all3_A-B": lambda s: s["A"]["all3"] - s["B"]["all3"], "all3_A-C": lambda s: s["A"]["all3"] - s["C"]["all3"],
     "derived_acc_A-B": lambda s: s["A"]["der"] - s["B"]["der"]}
pt = st(gids); rng = np.random.default_rng(42); bs = collections.defaultdict(list)
for _ in range(1000):
    smp = [gids[k] for k in rng.integers(0, len(gids), len(gids))]
    s = st(smp)
    for k, f in D.items():
        bs[k].append(f(s))
M["bootstrap_holdout"] = {k: {"point": float(f(pt)), "ci95": [float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))]} for k, f in D.items()}
# dev (training-cell combinations) -> holdout drop
M["dev_to_holdout_drop"] = {a: {"BA_dev": M["qa"][f"dev|3way|{a}"]["BA"], "BA_holdout": ba[a], "drop": M["qa"][f"dev|3way|{a}"]["BA"] - ba[a],
                                **({"globalMAE_dev": M["interval"][f"dev|{a}"]["global_MAE"], "globalMAE_holdout": M["interval"][f"holdout|{a}"]["global_MAE"],
                                    "derived_dev": rate(M["interval"][f"dev|{a}"]["derived_state_acc"]), "derived_holdout": rate(M["interval"][f"holdout|{a}"]["derived_state_acc"])}
                                   if a in ("A", "B") else {})} for a in ("A", "B", "C")}
M["text_only_bound"] = "each group: identical non-y text, three different answers -> any text-only predictor gets at most 1/3 of each group (group all-3 rate 0)"
M["analytic_solver_upper_bound"] = "100% (labels are the solver's output on the serialised values; re-check mismatch 0 in results/data/data_audit.json)"
M["training"] = {a: {"selected_epoch": SUM[a]["info"]["selected_epoch"], "qualified": SUM[a]["info"]["qualified"], "base_dev": SUM[a]["base_dev"],
                     "epochs": [{k: e.get(k) for k in ("epoch", "dev", "qualified", "train_sec", "weight_rel_change", "dev_global_mae")} for e in SUM[a]["epochs"]],
                     "timing": SUM[a]["timing"], "new_params": SUM[a]["info"]["new_params"], "n_unfrozen_original_params": SUM[a]["info"]["n_unfrozen_original_params"]}
                 for a in ("A", "B", "C")}
json.dump(M, open(f"{RES}/metrics.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

f = lambda x: f"{x[0]}/{x[1]}"
L = ["# Round 9 summary (analyze9.py)", ""]
for split in ("holdout", "dev"):
    for proto in ("3way", "free"):
        L += [f"## {split} | {proto}", "| arm | H | U | A | O | W | I(und/det) | BA | le_only | gt_only | both | group all-3 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            x = M["qa"][f"{split}|{proto}|{arm}"]; c = x["by_class_correct"]
            L.append(f"| {arm} | {f(x['H'])} | {f(x['U'])} | {f(x['A'])} | {f(x['O'])} | {f(x['W'])} | {x['I_und'][0]}/{x['I_det'][0]} | {x['BA']:.3f} | "
                     f"{f(c['le_only'])} | {f(c['gt_only'])} | {f(c['both'])} | {f(x['group_all3_correct'])} |")
        L.append("")
L += ["## interval diagnostics (A/B)", "| split | arm | local MAE | global MAE | pred empty | derived state acc | derived none | under-coverage | over-wide | derived vs QA disagree |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for k, x in M["interval"].items():
    s, a = k.split("|")
    L.append(f"| {s} | {a} | {x['local_MAE']:.3f} | {x['global_MAE']:.3f} | {f(x['pred_empty'])} | {f(x['derived_state_acc'])} | {f(x['derived_none'])} | "
             f"{f(x['under_coverage'])} | {f(x['over_wide'])} | {f(x['derived_vs_QA_disagree'])} |")
L += ["", "## gates", "```", json.dumps(g, indent=1), "```", "## bootstrap (holdout groups, 1000)", "```", json.dumps(M["bootstrap_holdout"], indent=1), "```",
      "## dev -> holdout", "```", json.dumps(M["dev_to_holdout_drop"], indent=1), "```", "## dev by epoch", "```", json.dumps(M["dev_by_epoch"], indent=1), "```"]
open(f"{RES}/summary.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
