"""Step 3 (CPU): linear probes + baselines, leave-one-template-out sanity CV on train, one locked evaluation on diag,
paired cluster bootstrap, pre-registered gate.  All settings come from config/lock.json (not re-tuned here).

python probe.py --feats <dir with feats_*.npz, meta_*.jsonl> --sample config/sample_list.jsonl \
                --enew e_new/items.jsonl --e3 e3/items.jsonl --out evidence/probe
"""
import argparse, collections, json, os, sys, time, warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import STRUCT_NAMES, structural, user_message  # noqa: E402

SEED = 42
GATE = ["T10_polarity", "T11_wrap", "T12_increments", "T14_tone"]
MAIN200 = ["T10_polarity", "T11_wrap", "T12_increments", "T13_excitation", "T14_tone"]
SUBSETS = {"GATE": GATE, "MAIN200": MAIN200, "T13_sep": ["T13_excitation"], "T15_sep": ["T15_coincide"],
           "ALL240": MAIN200 + ["T15_coincide"]}
MODELS = ["qwen35_4b", "timeomni4b"]

ap = argparse.ArgumentParser()
ap.add_argument("--feats", required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--enew", required=True)
ap.add_argument("--e3", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
T0 = time.time()

items = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l)
        items[r["id"]] = r
sample = [json.loads(l) for l in open(a.sample)]
tr = [s for s in sample if s["role"] == "train"]
dg = [s for s in sample if s["role"] == "diag"]
ytr = np.array([s["y_und"] for s in tr]); ydg = np.array([s["y_und"] for s in dg])
ttr = np.array([s["template"] for s in tr]); tdg = np.array([s["template"] for s in dg])
gdg = np.array([s["template"] + "|" + s["context_sha256"] for s in dg])  # bootstrap clusters

# ------------------------------------------------------------------ feature matrices
feat, missing = {}, {}
for m in MODELS:
    for cond in ("full", "text_only"):
        z = np.load(os.path.join(a.feats, f"feats_{m}_{cond}.npz"))
        idx = {i: k for k, i in enumerate(z["ids"].tolist())}
        for L in ("L32", "L16"):
            name = f"{m}:{cond}:{L}"
            miss = [s["id"] for s in sample if s["id"] not in idx]
            missing[name] = miss
            X = np.full((len(sample), z[L].shape[1]), np.nan, dtype=np.float64)
            for k, s in enumerate(sample):
                if s["id"] in idx:
                    X[k] = z[L][idx[s["id"]]]
            feat[name] = ("dense", X)
texts = [user_message(items[s["id"]], "text_only")[0]["content"] for s in sample]
feat["tfidf_textonly"] = ("text", np.array(texts, dtype=object))
feat["structural"] = ("dense", np.array([structural(items[s["id"]]) for s in sample], dtype=np.float64))
feat["majority"] = ("const", None)
missing.update({"tfidf_textonly": [], "structural": [], "majority": []})
ntr = len(tr)


def fit_predict(kind, Xtr, y, Xte):
    """returns (scores on Xte, n_convergence_warnings)"""
    if kind == "const":
        return np.full(len(Xte), float(np.mean(y))), 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        if kind == "text":
            vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2)
            A, B = vec.fit_transform(list(Xtr)), vec.transform(list(Xte))
        else:
            sc = StandardScaler().fit(Xtr)
            A, B = sc.transform(Xtr), sc.transform(Xte)
        clf = LogisticRegression(penalty="l2", C=1.0, class_weight=None, max_iter=2000, random_state=SEED,
                                 solver="lbfgs")
        clf.fit(A, y)
        p = clf.predict_proba(B)[:, 1]
        nconv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return p, nconv


def metrics(y, p):
    out = {"n": int(len(y)), "n_und": int(y.sum()), "n_det": int((1 - y).sum())}
    if len(set(y)) < 2:
        return out
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update({"AUROC": float(roc_auc_score(y, p)), "AUPRC": float(average_precision_score(y, p)),
                "BA": float(balanced_accuracy_score(y, pred)), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})
    return out


# ------------------------------------------------------------------ internal sanity: leave-one-template-out on train
loto, conv = {}, collections.Counter()
for name, (kind, X) in feat.items():
    res = {}
    for t in sorted(set(ttr)):
        trm, tem = ttr != t, ttr == t
        Xa = X[:ntr] if X is not None else np.zeros((ntr, 1))
        ok_tr = ~np.isnan(Xa).any(1) if kind == "dense" else np.ones(ntr, bool)
        p, nc = fit_predict(kind, Xa[trm & ok_tr], ytr[trm & ok_tr], Xa[tem & ok_tr])
        conv[name] += nc
        res[t] = metrics(ytr[tem & ok_tr], p)
    res["mean_AUROC"] = float(np.mean([res[t]["AUROC"] for t in sorted(set(ttr))]))
    loto[name] = res

# ------------------------------------------------------------------ final fit on 240 train, one evaluation on diag
scores, final = {}, {}
for name, (kind, X) in feat.items():
    Xa = X if X is not None else np.zeros((len(sample), 1))
    ok = ~np.isnan(Xa).any(1) if kind == "dense" else np.ones(len(sample), bool)
    p, nc = fit_predict(kind, Xa[:ntr][ok[:ntr]], ytr[ok[:ntr]], Xa[ntr:])
    conv[name] += nc
    p = np.where(ok[ntr:], p, np.nan)
    scores[name] = p
# common complete sample: items with a prediction from every configuration
complete = np.ones(len(dg), bool)
for p in scores.values():
    complete &= ~np.isnan(p)
n_missing_pred = {k: int(np.isnan(v).sum()) for k, v in scores.items()}

for name, p in scores.items():
    r = {}
    for sub, tl in SUBSETS.items():
        msk = np.isin(tdg, tl) & complete
        pooled = metrics(ydg[msk], p[msk])
        per = {t: metrics(ydg[(tdg == t) & complete], p[(tdg == t) & complete]) for t in tl}
        pooled["macro_AUROC"] = float(np.mean([per[t]["AUROC"] for t in tl if "AUROC" in per[t]]))
        pooled["macro_BA"] = float(np.mean([per[t]["BA"] for t in tl if "BA" in per[t]]))
        r[sub] = {"pooled": pooled, "per_template": per}
    final[name] = r

# ------------------------------------------------------------------ paired cluster bootstrap (stratified by template)
rng = np.random.default_rng(SEED)


def boot_idx(tl):
    idx = []
    for t in tl:
        groups = sorted(set(gdg[(tdg == t) & complete]))
        pick = rng.choice(len(groups), len(groups), replace=True)
        for g in pick:
            idx.extend(np.where((gdg == groups[g]) & complete)[0].tolist())
    return np.array(idx)


def auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) == 2 else np.nan


pairs = []
for m in MODELS:
    pairs += [(f"{m}:full:L32", f"{m}:text_only:L32"), (f"{m}:full:L32", "tfidf_textonly"),
              (f"{m}:full:L32", "structural"), (f"{m}:full:L16", f"{m}:text_only:L16"),
              (f"{m}:full:L16", "tfidf_textonly")]
pairs += [("qwen35_4b:full:L32", "timeomni4b:full:L32"), ("qwen35_4b:full:L16", "timeomni4b:full:L16")]
gate_stronger = {}
for m in MODELS:
    a_t = final[f"{m}:text_only:L32"]["GATE"]["pooled"]["AUROC"]; a_f = final["tfidf_textonly"]["GATE"]["pooled"]["AUROC"]
    gate_stronger[m] = f"{m}:text_only:L32" if a_t >= a_f else "tfidf_textonly"
boot = {}
for sub in ("GATE", "MAIN200"):
    tl = SUBSETS[sub]
    diffs = collections.defaultdict(list); single = collections.defaultdict(list); skipped = 0
    for b in range(1000):
        ix = boot_idx(tl)
        y = ydg[ix]
        if len(set(y)) < 2:
            skipped += 1; continue
        for x1, x2 in pairs:
            diffs[f"{x1} - {x2}"].append(auc(y, scores[x1][ix]) - auc(y, scores[x2][ix]))
        for name in scores:
            if name != "majority":
                single[name].append(auc(y, scores[name][ix]))
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    boot[sub] = {"skipped": skipped,
                 "diff": {k: {"point": float(final[k.split(' - ')[0]][sub]['pooled']['AUROC'] -
                                             final[k.split(' - ')[1]][sub]['pooled']['AUROC']), "ci95": ci(v)}
                          for k, v in diffs.items()},
                 "auroc_ci95": {k: ci(v) for k, v in single.items()}}

# ------------------------------------------------------------------ pre-registered gate
gate = {}
for m in MODELS:
    full = f"{m}:full:L32"; strong = gate_stronger[m]
    A_full = final[full]["GATE"]["pooled"]["AUROC"]; A_str = final[strong]["GATE"]["pooled"]["AUROC"]
    A_struct = final["structural"]["GATE"]["pooled"]["AUROC"]
    key = f"{full} - {strong}"
    ci_d = boot["GATE"]["diff"][key]["ci95"]
    drop = {}
    for t in GATE:
        tl = [x for x in GATE if x != t]
        msk = np.isin(tdg, tl) & complete
        af = roc_auc_score(ydg[msk], scores[full][msk]); as_ = roc_auc_score(ydg[msk], scores[strong][msk])
        drop[t] = {"AUROC_full": float(af), "margin": float(af - as_), "ok": bool(af >= 0.75 and af - as_ >= 0.05)}
    c1, c2 = A_full >= 0.75, A_full - A_str >= 0.05
    c3 = ci_d[0] > 0
    c4 = all(d["ok"] for d in drop.values())
    if c1 and c2 and c3 and c4:
        verdict = "过线：支持进一步证据依赖验证（未做反事实配对，不能宣布 H1）"
    else:
        why = [w for w, c in (("AUROC<.75", c1), ("优势<.05", c2), ("差值区间未排除0", c3), ("受单一题型驱动", c4)) if not c]
        verdict = "未过线（" + "、".join(why) + "）：" + ("不确定（差值区间跨 0）" if ci_d[0] <= 0 <= ci_d[1] else "当前读出/样本诊断阴性")
    shortcut = A_struct >= A_full - 0.02
    gate[m] = {"full_AUROC": A_full, "stronger_textual": strong, "stronger_AUROC": A_str, "margin": A_full - A_str,
               "margin_ci95": ci_d, "AUROC>=.75": c1, "margin>=.05": c2, "ci_excludes_0": c3,
               "drop_one_template": drop, "not_single_template_driven": c4, "structural_AUROC": A_struct,
               "shortcut_flag": shortcut, "verdict": verdict + ("；另标记：可能利用生成器捷径/简单统计，待查" if shortcut else "")}

# ------------------------------------------------------------------ outputs
with open(os.path.join(a.out, "predictions_diag.csv"), "w") as f:
    cols = list(scores)
    f.write("id,template,context_group,y_und," + ",".join(cols) + "\n")
    for k, s in enumerate(dg):
        f.write(f"{s['id']},{s['template']},{s['context_sha256'][:12]},{s['y_und']}," +
                ",".join("" if np.isnan(scores[c][k]) else f"{scores[c][k]:.6f}" for c in cols) + "\n")
json.dump({"loto_train": loto, "final_diag": final, "bootstrap": boot, "gate": gate,
           "convergence_warnings": dict(conv), "missing_features": {k: len(v) for k, v in missing.items()},
           "missing_feature_ids": {k: v for k, v in missing.items() if v}, "n_missing_pred": n_missing_pred,
           "n_complete_diag": int(complete.sum()), "struct_names": STRUCT_NAMES, "cpu_sec": round(time.time() - T0, 1),
           "versions": {"sklearn": __import__("sklearn").__version__, "numpy": np.__version__,
                        "python": sys.version.split()[0]}},
          open(os.path.join(a.out, "results.json"), "w"), indent=1)

# compact console tables
short = lambda n: n.replace("qwen35_4b", "Qwen").replace("timeomni4b", "TimeOmni").replace("text_only", "text")
print(f"complete diag items {complete.sum()}/{len(dg)}; missing preds {n_missing_pred}; conv warnings {dict(conv)}")
print("LOTO train mean AUROC:", {short(k): round(v['mean_AUROC'], 3) for k, v in loto.items()})
for sub in SUBSETS:
    print(f"\n== {sub}  (pooled AUROC / AUPRC / BA | macro AUROC)")
    for n in scores:
        P = final[n][sub]["pooled"]
        if "AUROC" in P:
            print(f"  {short(n):22s} {P['AUROC']:.3f} / {P['AUPRC']:.3f} / {P['BA']:.3f} | {P['macro_AUROC']:.3f}  "
                  f"TN{P['TN']} FP{P['FP']} FN{P['FN']} TP{P['TP']} (n={P['n']})")
print("\nGATE verdicts:")
for m, g in gate.items():
    print(" ", m, json.dumps({k: v for k, v in g.items() if k != "drop_one_template"}, ensure_ascii=False))
