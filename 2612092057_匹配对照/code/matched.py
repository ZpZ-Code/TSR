"""Step 2: within-template (A) vs matched cross-template (B) probes on identical e3 test folds.
python matched.py --out <evidence dir>
Settings: config/lock.json.  Writes folds.jsonl, matched_sources.jsonl, matched_predictions.npz/.csv, matched_results.json,
matched_console.txt.
"""
import argparse, collections, json, os, sys, time

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIAG_T, GATE, MODELS, SEED, TRAIN_T, auc_fast, fit_predict, load, numstats_matrix  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
T0 = time.time()
lock = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "lock.json")))
sample, items, feats, texts, struct, num, problems = load(lock)
if problems:
    sys.exit("integrity problems -> stop: " + "; ".join(problems))
ids = np.array([s["id"] for s in sample]); y = np.array([s["y_und"] for s in sample])
tmpl = np.array([s["template"] for s in sample]); role = np.array([s["role"] for s in sample])
grp = np.array([s["context_sha256"] for s in sample])
CONFIGS = [f"{m}:{c}:{L}" for m in MODELS for L in ("L32", "L16") for c in ("full", "text_only")] + \
          ["tfidf_textonly", "structural", "numstats", "majority"]


def get(name, tr_idx, te_idx):
    if name in feats:
        return "dense", feats[name][tr_idx], feats[name][te_idx]
    if name == "tfidf_textonly":
        return "text", texts[tr_idx], texts[te_idx]
    if name == "structural":
        return "dense", struct[tr_idx], struct[te_idx]
    if name == "numstats":
        A, B = numstats_matrix(num[tr_idx], num[te_idx], struct[tr_idx], struct[te_idx])
        return "dense", A, B
    return "const", np.zeros((len(tr_idx), 1)), np.zeros((len(te_idx), 1))


# ------------------------------------------------------------------ folds (per diag template)
folds, fold_log = {}, []
for ti, t in enumerate(DIAG_T):
    idx = np.where((role == "diag") & (tmpl == t))[0]
    for k_splits in (4, 3):
        sgk = StratifiedGroupKFold(n_splits=k_splits, shuffle=True, random_state=SEED)
        sp = [(idx[a_], idx[b_]) for a_, b_ in sgk.split(np.zeros(len(idx)), y[idx], grp[idx])]
        ok = all(len(set(y[te])) == 2 for _, te in sp)
        if ok:
            break
    folds[t] = sp
    for k, (trn, te) in enumerate(sp):
        assert not (set(grp[trn]) & set(grp[te])), "context group crosses folds"
        fold_log.append({"template": t, "n_splits": k_splits, "fold": k, "test_ids": ids[te].tolist(),
                         "test_n_und": int(y[te].sum()), "test_n_det": int((1 - y[te]).sum()),
                         "A_train_n_und": int(y[trn].sum()), "A_train_n_det": int((1 - y[trn]).sum()),
                         "both_classes_in_test": bool(len(set(y[te])) == 2)})

# ------------------------------------------------------------------ matched cross-template training sets (arm B)
pool = {(t, c): sorted(np.where((role == "train") & (tmpl == t) & (y == c))[0].tolist(), key=lambda i: ids[i])
        for t in TRAIN_T for c in (0, 1)}
srcB, src_log = {}, []
for ti, t in enumerate(DIAG_T):
    for k, (trn, te) in enumerate(folds[t]):
        rng = np.random.default_rng([SEED, ti, k])
        chosen = []
        for c in (0, 1):  # det then und
            n = int((y[trn] == c).sum())
            base, rem = divmod(n, 3)
            order = rng.permutation(TRAIN_T).tolist()
            alloc = {tt: base + (1 if order.index(tt) < rem else 0) for tt in TRAIN_T}
            for tt in TRAIN_T:
                cand = pool[(tt, c)]
                chosen += rng.choice(cand, alloc[tt], replace=False).tolist()
        srcB[(t, k)] = np.array(sorted(chosen))
        src_log.append({"template": t, "fold": k, "B_train_ids": ids[srcB[(t, k)]].tolist(),
                        "B_by_template_class": dict(collections.Counter(f"{tmpl[i]}|{'und' if y[i] else 'det'}"
                                                                        for i in srcB[(t, k)])),
                        "B_n_und": int(y[srcB[(t, k)]].sum()), "B_n_det": int((1 - y[srcB[(t, k)]]).sum())})
        assert y[srcB[(t, k)]].sum() == y[trn].sum() and len(srcB[(t, k)]) == len(trn)

# ------------------------------------------------------------------ reference: round-2 full-train (240 e_new) probe
ref_tr = np.where(role == "train")[0]

# ------------------------------------------------------------------ fit / predict
pred = {}  # (arm, config) -> dec over all diag rows (by global index), prob
nconv = collections.Counter()
diag_idx = np.where(role == "diag")[0]
for arm in ("A", "B", "R"):
    for name in CONFIGS:
        dec = np.full(len(sample), np.nan); prob = np.full(len(sample), np.nan)
        if arm == "R":
            kind, Xtr, Xte = get(name, ref_tr, diag_idx)
            d, p, nc = fit_predict(kind, Xtr, y[ref_tr], Xte); nconv[(arm, name)] += nc
            dec[diag_idx], prob[diag_idx] = d, p
        else:
            for t in DIAG_T:
                for k, (trn, te) in enumerate(folds[t]):
                    tr_idx = trn if arm == "A" else srcB[(t, k)]
                    kind, Xtr, Xte = get(name, tr_idx, te)
                    d, p, nc = fit_predict(kind, Xtr, y[tr_idx], Xte); nconv[(arm, name)] += nc
                    dec[te], prob[te] = d, p
        pred[(arm, name)] = (dec, prob)

# ------------------------------------------------------------------ metrics
def fold_metrics(arm, name, t, k, sel=None):
    te = folds[t][k][1] if sel is None else sel
    d, p = pred[(arm, name)][0][te], pred[(arm, name)][1][te]
    yy = y[te]
    npos, nneg = int(yy.sum()), int((1 - yy).sum())
    m = {"n_und": npos, "n_det": nneg, "AUROC": auc_fast(yy, d)}
    if npos and nneg:
        m["AP"] = float(average_precision_score(yy, d)) if name != "majority" else npos / len(yy)
        m["BA"] = float(balanced_accuracy_score(yy, (p >= 0.5).astype(int)))
    return m


def template_score(arm, name, t, sel_by_fold=None):
    ws, vs, wa, va, wb, vb = [], [], [], [], [], []
    per = []
    for k in range(len(folds[t])):
        m = fold_metrics(arm, name, t, k, None if sel_by_fold is None else sel_by_fold[k])
        per.append(m)
        w = m["n_und"] * m["n_det"]
        if w and not np.isnan(m["AUROC"]):
            ws.append(w); vs.append(m["AUROC"]); wa.append(m["n_und"]); va.append(m["AP"]); wb.append(m["n_und"] + m["n_det"]); vb.append(m["BA"])
    if not ws:
        return {"AUROC": np.nan, "AP": np.nan, "BA": np.nan, "folds": per}
    return {"AUROC": float(np.average(vs, weights=ws)), "AP": float(np.average(va, weights=wa)),
            "BA": float(np.average(vb, weights=wb)), "folds": per}


res = {arm: {name: {t: template_score(arm, name, t) for t in DIAG_T} for name in CONFIGS} for arm in ("A", "B", "R")}
macro = lambda arm, name, R=res: float(np.mean([R[arm][name][t]["AUROC"] for t in GATE]))
stronger = {}
for m in MODELS:
    for L in ("L32", "L16"):
        for arm in ("A", "B"):
            c1, c2 = f"{m}:text_only:{L}", "tfidf_textonly"
            stronger[(m, L, arm)] = c1 if macro(arm, c1) >= macro(arm, c2) else c2

# ------------------------------------------------------------------ paired fold-internal context-group bootstrap
rng = np.random.default_rng(SEED)
B = 1000
keys = [(arm, n) for arm in ("A", "B", "R") for n in CONFIGS if n != "majority"]
boot = {key: {t: [] for t in DIAG_T} for key in keys}
zero_w = 0
gidx = {}
for t in DIAG_T:
    for k, (_, te) in enumerate(folds[t]):
        g = sorted(set(grp[te]))
        gidx[(t, k)] = [te[grp[te] == x] for x in g]
for b in range(B):
    sel = {}
    for t in DIAG_T:
        sel[t] = []
        for k in range(len(folds[t])):
            G = gidx[(t, k)]
            pick = rng.integers(0, len(G), len(G))
            s = np.concatenate([G[i] for i in pick])
            sel[t].append(s)
            if len(set(y[s])) < 2:
                zero_w += 1
    for key in keys:
        dec = pred[key][0]
        for t in DIAG_T:
            ws, vs = [], []
            for s in sel[t]:
                yy = y[s]; w = int(yy.sum()) * int((1 - yy).sum())
                if w:
                    ws.append(w); vs.append(auc_fast(yy, dec[s]))
            boot[key][t].append(np.average(vs, weights=ws) if ws else np.nan)
BT = {key: {t: np.array(v) for t, v in d.items()} for key, d in boot.items()}
ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
gm = lambda key: np.mean([BT[key][t] for t in GATE], axis=0)


def diff_stats(k1, k2):
    out = {"GATE_macro": {"point": macro(k1[0], k1[1]) - macro(k2[0], k2[1]), "ci95": ci(gm(k1) - gm(k2))}}
    for t in DIAG_T:
        out[t] = {"point": res[k1[0]][k1[1]][t]["AUROC"] - res[k2[0]][k2[1]][t]["AUROC"],
                  "ci95": ci(BT[k1][t] - BT[k2][t])}
    return out


comparisons = {}
for m in MODELS:
    for L in ("L32", "L16"):
        f = f"{m}:full:{L}"
        comparisons[f"{f} A-B"] = diff_stats(("A", f), ("B", f))
        comparisons[f"{f} A-R(ref)"] = diff_stats(("A", f), ("R", f))
        for arm in ("A", "B"):
            comparisons[f"{f} {arm}: full-{stronger[(m, L, arm)]}"] = diff_stats((arm, f), (arm, stronger[(m, L, arm)]))
        comparisons[f"{f} A: full-numstats"] = diff_stats(("A", f), ("A", "numstats"))
for n in ("tfidf_textonly", "structural", "numstats") + tuple(f"{m}:text_only:L32" for m in MODELS):
    comparisons[f"{n} A-B"] = diff_stats(("A", n), ("B", n))
singles = {f"{arm}|{n}": {"GATE_macro": {"point": macro(arm, n), "ci95": ci(gm((arm, n)))},
                          **{t: {"point": res[arm][n][t]["AUROC"], "ci95": ci(BT[(arm, n)][t])} for t in DIAG_T}}
           for arm, n in keys}

# ------------------------------------------------------------------ exploratory screening (primary L32)
screen = {}
for m in MODELS:
    f = f"{m}:full:L32"; st = stronger[(m, "L32", "A")]
    A_ = macro("A", f); txt = macro("A", st); B_ = macro("B", f); num_ = macro("A", "numstats")
    d_txt = comparisons[f"{f} A: full-{st}"]["GATE_macro"]
    d_ab = comparisons[f"{f} A-B"]["GATE_macro"]
    pos_dirs = sum(comparisons[f"{f} A-B"][t]["point"] > 0 for t in GATE)
    c_support = A_ >= 0.75 and A_ - txt >= 0.05 and d_ab["point"] >= 0.10 and pos_dirs >= 3
    no_clear_txt = (A_ - txt < 0.05) or (d_txt["ci95"][0] <= 0 <= d_txt["ci95"][1])
    if c_support:
        v = "支持“局部可读出、迁移瓶颈”线索"
    elif A_ < 0.65 and no_clear_txt:
        v = "本协议下局部读出也弱"
    else:
        v = "混合/不确定"
    screen[m] = {"A_full_GATE": A_, "stronger_text_A": st, "stronger_text_A_GATE": txt, "A_minus_text": A_ - txt,
                 "A_minus_text_ci95": d_txt["ci95"], "B_full_GATE": B_, "A_minus_B": d_ab["point"], "A_minus_B_ci95": d_ab["ci95"],
                 "A_minus_B_positive_templates": int(pos_dirs), "numstats_A_GATE": num_,
                 "numstats_flag": bool(num_ >= A_ - 0.02), "verdict": v +
                 ("；另列：可能可由简单数值统计解释" if num_ >= A_ - 0.02 else "")}

# ------------------------------------------------------------------ outputs
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "folds.jsonl"), "w") as fh:
    for r in fold_log: fh.write(json.dumps(r) + "\n")
with open(os.path.join(a.out, "matched_sources.jsonl"), "w") as fh:
    for r in src_log: fh.write(json.dumps(r) + "\n")
fold_of = {}
for t in DIAG_T:
    for k, (_, te) in enumerate(folds[t]):
        for i in te: fold_of[i] = k
np.savez(os.path.join(a.out, "matched_predictions.npz"), ids=ids[diag_idx], y_und=y[diag_idx], template=tmpl[diag_idx],
         fold=np.array([fold_of[i] for i in diag_idx]),
         **{f"{arm}__dec__{n}": pred[(arm, n)][0][diag_idx] for arm in ("A", "B", "R") for n in CONFIGS},
         **{f"{arm}__prob__{n}": pred[(arm, n)][1][diag_idx] for arm in ("A", "B", "R") for n in CONFIGS})
with open(os.path.join(a.out, "matched_predictions.csv"), "w") as fh:
    cols = [(arm, n) for arm in ("A", "B", "R") for n in CONFIGS]
    fh.write("id,template,fold,context_group,y_und," + ",".join(f"{arm}:dec:{n},{arm}:prob:{n}" for arm, n in cols) + "\n")
    for i in diag_idx:
        fh.write(f"{ids[i]},{tmpl[i]},{fold_of[i]},{grp[i][:12]},{y[i]}," +
                 ",".join(f"{pred[c][0][i]:.17g},{pred[c][1][i]:.17g}" for c in cols) + "\n")
json.dump({"templates": res, "stronger_text": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in stronger.items()},
           "comparisons": comparisons, "singles": singles, "screening": screen,
           "bootstrap": {"reps": B, "folds_with_one_class_events": zero_w},
           "convergence_warnings": {f"{k[0]}|{k[1]}": v for k, v in nconv.items()},
           "n_splits": {t: len(folds[t]) for t in DIAG_T}, "cpu_sec": round(time.time() - T0, 1)},
          open(os.path.join(a.out, "matched_results.json"), "w"), indent=1, default=float)

# console
sh = lambda n: n.replace("qwen35_4b", "Q").replace("timeomni4b", "T").replace("text_only", "text").replace("tfidf_textonly", "TFIDF")
out = [f"n_splits {dict((t, len(folds[t])) for t in DIAG_T)}; bootstrap one-class fold events {zero_w}; conv warnings total {sum(nconv.values())}"]
out.append("\nTemplate-level AUROC (fold-pair-weighted)  A=within / B=matched cross / R=round-2 full-train ref")
out.append("config | " + " | ".join(t.split("_")[0] for t in DIAG_T) + " | GATE macro")
for n in CONFIGS:
    for arm in ("A", "B", "R"):
        out.append(f"{arm} {sh(n):12s} | " + " | ".join(f"{res[arm][n][t]['AUROC']:.2f}" for t in DIAG_T) + f" | {macro(arm, n):.3f}")
out.append("\nKey differences (GATE macro point [95% CI])")
for k, v in comparisons.items():
    g = v["GATE_macro"]
    out.append(f"  {sh(k):45s} {g['point']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]  per-template: " +
               " ".join(f"{t.split('_')[0]}:{v[t]['point']:+.2f}" for t in DIAG_T))
out.append("\nScreening:")
for m, s in screen.items():
    out.append(f"  {m}: " + json.dumps(s, ensure_ascii=False))
out.append(f"cpu_sec {time.time() - T0:.1f}")
open(os.path.join(a.out, "matched_console.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
