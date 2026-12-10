"""Shared loading, integrity checks, feature builders and the fixed classifier for round 3 (CPU only)."""
import hashlib, json, math, os, sys, warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import structural, user_message  # noqa: E402  (frozen round-2 copy)

ROOT = "/data/datasets/zpz/warehouse/TSC"
R2 = f"{ROOT}/诊断/2612091935_表征探针"
ENEW = f"{ROOT}/det2/data/e_new/items.jsonl"
E3 = f"{ROOT}/det2/data/e3/items.jsonl"
MODELS = ["qwen35_4b", "timeomni4b"]
DIAG_T = ["T10_polarity", "T11_wrap", "T12_increments", "T13_excitation", "T14_tone", "T15_coincide"]
GATE = ["T10_polarity", "T11_wrap", "T12_increments", "T14_tone"]
TRAIN_T = ["T6_alias", "T7_clock", "T9_common_driver"]
SEED = 42


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(lock):
    exp = lock["inputs (must match round 2; checked by code, mismatch -> stop and report)"]
    paths = {f"feats_{m}_{c}.npz": f"{R2}/evidence/feats/feats_{m}_{c}.npz" for m in MODELS for c in ("full", "text_only")}
    paths.update({"sample_list.jsonl": f"{R2}/config/sample_list.jsonl", "e_new/items.jsonl": ENEW, "e3/items.jsonl": E3})
    problems = [f"{k}: sha256 {sha_file(p)} != locked {exp[k]}" for k, p in paths.items() if sha_file(p) != exp[k]]
    sample = [json.loads(l) for l in open(paths["sample_list.jsonl"])]
    items = {}
    for p in (ENEW, E3):
        for l in open(p):
            r = json.loads(l)
            items[r["id"]] = r
    ids = [s["id"] for s in sample]
    for s in sample:
        if s["y_und"] != int(not items[s["id"]]["determinable"]):
            problems.append(f"label mismatch {s['id']}")
    feats = {}
    for m in MODELS:
        for c in ("full", "text_only"):
            z = np.load(paths[f"feats_{m}_{c}.npz"])
            zid = z["ids"].tolist()
            if sorted(zid) != sorted(ids):
                problems.append(f"{m}/{c}: id set differs from sample_list")
            pos = {i: k for k, i in enumerate(zid)}
            for L in ("L32", "L16"):
                X = z[L]
                if X.shape != (480, 2560):
                    problems.append(f"{m}/{c}/{L}: shape {X.shape}")
                if not np.isfinite(X).all():
                    problems.append(f"{m}/{c}/{L}: non-finite values")
                feats[f"{m}:{c}:{L}"] = X[[pos[i] for i in ids]].astype(np.float64)
    texts = np.array([user_message(items[i], "text_only")[0]["content"] for i in ids], dtype=object)
    struct = np.array([structural(items[i]) for i in ids], dtype=np.float64)
    num = np.array([numstats(items[i]) for i in ids], dtype=np.float64)
    return sample, items, feats, texts, struct, num, problems


def numstats(item):
    """21 per-item statistics (7 per-series stats aggregated by min/mean/max over series); NaN where undefined."""
    per = []
    for v in item["series_text"].values():
        x = np.array([float(t) for t in (s.strip() for s in v.split(",")) if t and t != "NaN"], dtype=np.float64)
        x = x[np.isfinite(x)]
        full = np.array([float(t) if t.strip() != "NaN" else np.nan for t in v.split(",")], dtype=np.float64)
        d = np.diff(full)
        d = d[np.isfinite(d)]
        if len(x) == 0:
            per.append([np.nan] * 7)
            continue
        per.append([x.min(), x.max(), x.mean(), x.std(ddof=0), x.max() - x.min(), x[-1] - x[0],
                    np.abs(d).mean() if len(d) else np.nan])
    P = np.array(per, dtype=np.float64)  # [n_series, 7]
    out = []
    for agg in (np.nanmin, np.nanmean, np.nanmax):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out.extend(agg(P, axis=0).tolist())
    return out


NUM_NAMES = [f"{a}_{s}" for a in ("min", "mean", "max") for s in
             ("min", "max", "mean", "std", "range", "last_minus_first", "mean_abs_diff")]


def numstats_matrix(num_tr, num_te, struct_tr, struct_te):
    """impute with training-subset median (all-missing column -> 0) + missing indicators + structural features"""
    med = np.nanmedian(np.where(np.isnan(num_tr).all(0, keepdims=True), 0.0, num_tr), axis=0) \
        if len(num_tr) else np.zeros(num_tr.shape[1])
    med = np.where(np.isnan(med), 0.0, med)
    f = lambda N: np.where(np.isnan(N), med, N)
    return (np.hstack([f(num_tr), np.isnan(num_tr).astype(float), struct_tr]),
            np.hstack([f(num_te), np.isnan(num_te).astype(float), struct_te]))


def fit_predict(kind, Xtr, y, Xte):
    """returns (decision_function float64, probability float64, n_convergence_warnings)"""
    if kind == "const":
        p = float(np.mean(y))
        dec = math.log(p / (1 - p)) if 0 < p < 1 else 0.0
        return np.full(len(Xte), dec), np.full(len(Xte), p), 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        if kind == "text":
            vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2)
            A, B = vec.fit_transform(list(Xtr)), vec.transform(list(Xte))
        else:
            sc = StandardScaler().fit(Xtr)
            A, B = sc.transform(Xtr), sc.transform(Xte)
        clf = LogisticRegression(penalty="l2", C=1.0, class_weight=None, max_iter=2000, random_state=SEED, solver="lbfgs")
        clf.fit(A, y)
        dec = clf.decision_function(B).astype(np.float64)
        prob = clf.predict_proba(B)[:, 1].astype(np.float64)
        nconv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return dec, prob, nconv


def auc_fast(y, s):
    """AUROC with ties = 0.5 (pairwise; small n)"""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)
