"""Round 7 step 0 (CPU, read-only on the item banks): split + re-judged candidate labels + continuous signed margins + audits.
python data7.py   -> ../config/items_r7.jsonl, ../results/data/{data7.txt, margin_audit.json, split_audit.json, examples.json}

Pool (train + internal dev): e_new T6-T9, e3 T10/T13/T15 (T10 was a round-4..6 GATE template -> now training data; GATE no longer
independent). Held-out development set: the fixed round-4 list, templates T11/T12/T14 (120 items).
Labels: candidate consistency is RE-JUDGED with the generators' own criteria on the VISIBLE 2-decimal series and the constraints
stated in context/question/options (field `checks` only compared, never used as the label).
Margins (supervision only, never model input): signed, positive = feasible. Normalised by the threshold of the same inequality
(chi2 RSS bound, rate bound, jump bound, step bound) or by the width of the allowed range (T7 offset D, T11 modulus M=1000,
T12 start interval b-a). OR over a parameter space = max of normalised margins, AND = min. target = tanh(m_norm).
Mask (binary label only): |m_norm| < EPS or exactly on a strict-inequality boundary.
"""
import collections, hashlib, json, os, re, sys

import numpy as np
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/datasets/zpz/warehouse/TSC"
GEN = f"{ROOT}/det2/code"
sys.path.insert(0, GEN)
from gen_items import plausible  # noqa: E402
from gen_items2 import T6_SIG, T7_SIG, T8_DMAX, T8_SIG, T9_DMAX, T9_SIG, T9_STEP, t6_rss, t7_onset  # noqa: E402
from gen_items3 import Q, T10_ALLOW, T11_M, T13_KMAX, T13_KMIN, T13_SIG, T15_SIG, T15_SMIN, t13_rss, t15_rss  # noqa: E402

LOCK = {"e_new/items.jsonl": "56af414cd7c99dd6773d12c70d0538a885acfc3afee92bdb1a88b54f517957aa",
        "e3/items.jsonl": "027ffc7aa2edf56f22d52771038491875e18ddab868cb62dfd9e8d08a08ac75e",
        "items_r4.jsonl": "0df71b833e68d160d2d59d1b472311e05a80ef2a73e09a1a2db552684574fd5b"}
ENEW, E3 = f"{ROOT}/det2/data/e_new/items.jsonl", f"{ROOT}/det2/data/e3/items.jsonl"
R4 = f"{ROOT}/诊断/2612092127_CEC原型/config/items_r4.jsonl"
POOL_T = ["T6_alias", "T7_clock", "T8_room_lag", "T9_common_driver", "T10_polarity", "T13_excitation", "T15_coincide"]
HOLD_T = ["T11_wrap", "T12_increments", "T14_tone"]
FAMILY = {"T11_wrap": "accumulation (shares cumulative-sum mechanism with T12)", "T12_increments": "accumulation (shares with T11)",
          "T14_tone": "periodic fit (shares sinusoid least-squares family with T6 in training)"}
EPS = 0.01
CANNOT = "Cannot be determined from the given data"
OUT, EV = f"{HERE}/../config", f"{HERE}/../results/data"
os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
log = []
P = lambda *s: (print(*s), log.append(" ".join(map(str, s))))
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
sha = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

for k, p in (("e_new/items.jsonl", ENEW), ("e3/items.jsonl", E3), ("items_r4.jsonl", R4)):
    assert shaf(p) == LOCK[k], f"hash mismatch {k}"
gen_hash = {f: shaf(f"{GEN}/{f}") for f in ("gen_items.py", "gen_items2.py", "gen_items3.py")}
P("hash ok: item banks + round-4 list; generators", {k: v[:12] for k, v in gen_hash.items()})
items = {}
for p in (ENEW, E3):
    for l in open(p):
        r = json.loads(l); items[r["id"]] = r


def ser(it, k=None):
    st = it["series_text"]; k = k or list(st)[0]
    return np.array([np.nan if t.strip() == "NaN" else float(t) for t in st[k].split(",")], dtype=np.float64)


num = lambda pat, s: float(re.search(pat, s).group(1))
thr_chi = lambda n, k, sig, q=0.999: sig ** 2 * chi2.ppf(q, max(n - k, 1))     # plausible(rss) <=> rss <= thr_chi


def M(raw, scale, strict, formula, extra=None):
    """one candidate's verdict: label from the criterion itself; m_norm = raw / scale"""
    m = raw / scale
    lab = (m > 0) if strict else (m >= 0)
    masked = abs(m) < EPS or (strict and raw == 0)
    return {"label": bool(lab), "raw": float(raw), "scale": float(scale), "m_norm": float(m), "strict": strict, "formula": formula,
            "valid": not masked, "target": float(np.tanh(m)) if not masked else None, **(extra or {})}


def OR(vs, formula):
    best = max(vs, key=lambda v: v["m_norm"])
    out = dict(best); out["formula"] = formula; out["label"] = any(v["label"] for v in vs)
    out["valid"] = not (abs(best["m_norm"]) < EPS or (best["strict"] and best["raw"] == 0))
    out["target"] = float(np.tanh(best["m_norm"])) if out["valid"] else None
    return out


def AND(vs, formula):
    worst = min(vs, key=lambda v: v["m_norm"])
    out = dict(worst); out["formula"] = formula; out["label"] = all(v["label"] for v in vs)
    out["valid"] = not (abs(worst["m_norm"]) < EPS or (worst["strict"] and worst["raw"] == 0))
    out["target"] = float(np.tanh(worst["m_norm"])) if out["valid"] else None
    return out


def chi_margin(rss, n, k, sig, q=0.999, tag=""):
    t = thr_chi(n, k, sig, q)
    v = M(t - rss, t, False, f"(thr - rss)/thr, thr = {sig:g}^2 * chi2.ppf({q}, {n}-{k}) {tag}".strip())
    assert v["label"] == bool(plausible(rss, n, k, sig, q)) or abs(v["m_norm"]) < 1e-9, "chi criterion mismatch"
    return v


def verify(it):
    t, c, qn = it["template"], it["context"], it["question"]
    if t == "T6_alias":
        y = ser(it); L = len(y)
        return {k: chi_margin(t6_rss(y, float(txt.split(" Hz")[0])), L, 3, T6_SIG, tag=f"[f={txt}]") for k, txt in it["answer_opts"].items()}
    if t == "T7_clock":
        D = int(num(r"offset of at most (\d+) samples", c))
        da = t7_onset(ser(it, "sensor_B")) - t7_onset(ser(it, "sensor_A"))
        return {"b_after": M(da + D, D, True, "(da + D)/D > 0, da = onset_B - onset_A (onset: first |x| > 0.5)", {"da": da}),
                "a_after": M(D - da, D, True, "(D - da)/D > 0", {"da": da})}
    if t == "T8_room_lag":
        r1, r2 = ser(it, "room_1"), ser(it, "room_2"); L = len(r1)

        def lead(a, b):
            return OR([chi_margin(float(((b[d:] - a[:-d]) ** 2).sum()), L - d, 0, np.sqrt(2) * T8_SIG, tag=f"[d={d}]") for d in range(1, T8_DMAX + 1)],
                      f"max_d (thr_d - rss_d)/thr_d, d = 1..{T8_DMAX}, rss_d = sum (follower[d:] - leader[:-d])^2, sigma = sqrt2*{T8_SIG}")
        return {"r1": lead(r1, r2), "r2": lead(r2, r1)}
    if t == "T9_common_driver":
        x, y = ser(it, "X"), ser(it, "Y"); L = len(y)
        direct = OR([chi_margin(float(((y[k:] - x[:-k]) ** 2).sum()), L - k, 0, np.sqrt(2) * T9_SIG, tag=f"[k={k}]") for k in range(1, T9_DMAX + 1)],
                    f"max_k (thr_k - rss_k)/thr_k, k = 1..{T9_DMAX}")
        jump = float(np.abs(np.diff(y)).max()); lim = T9_STEP + 6 * T9_SIG
        return {"direct": direct, "common": M(lim - jump, lim, False, f"({lim:g} - max|dY|)/{lim:g} >= 0", {"jump": jump})}
    if t == "T10_polarity":
        y = ser(it); dy = np.diff(y); net = float(np.mean(y[-5:]) - np.mean(y[:5]))
        out = {}
        for h, p in (("higher", int(np.sign(net))), ("lower", -int(np.sign(net)))):
            out[h] = M(T10_ALLOW - float(np.max(p * dy)), T10_ALLOW, False, f"({T10_ALLOW:g} - max(p*dy))/{T10_ALLOW:g} >= 0, p = polarity making '{h}' true")
        return out
    if t == "T11_wrap":
        R = int(num(r"more than (\d+) parts per hour", c)); K = int(num(r"compared with (\d+)", qn))
        obs = ser(it).astype(np.int64); d = np.diff(obs) % T11_M; extra = (R - d) // T11_M
        tmin, tmax = int(d.sum()), int(d.sum() + T11_M * extra.sum())
        return {"more": M(tmax - K, T11_M, True, f"(tmax - K)/{T11_M} > 0", {"tmax": tmax}),
                "notmore": M(K - tmin, T11_M, False, f"(K - tmin)/{T11_M} >= 0", {"tmin": tmin})}
    if t == "T12_increments":
        m = re.search(r"between ([\d.]+) m and ([\d.]+) m", c); a, b = float(m.group(1)), float(m.group(2))
        thr = num(r"exceed ([\d.]+) m", qn); Mx = float(max(0.0, np.cumsum(ser(it)).max()))
        return {"yes": M(round(b + Mx - thr, 10), b - a, True, "(b + Mx - thr)/(b - a) > 0"),
                "no": M(round(thr - (a + Mx), 10), b - a, False, "(thr - (a + Mx))/(b - a) >= 0")}
    if t == "T13_excitation":
        u, y = ser(it, "valve"), ser(it, "temperature"); L = len(y)
        kg = np.concatenate([np.linspace(-T13_KMAX, -T13_KMIN, 251), np.linspace(T13_KMIN, T13_KMAX, 251)])
        return {"affects": chi_margin(min(t13_rss(y, u, kk) for kk in kg), L, 2, T13_SIG, Q, tag="[min over the generator's k grid]"),
                "none": chi_margin(t13_rss(y, u, 0.0), L, 1, T13_SIG, Q)}
    if t == "T14_tone":
        y = ser(it); L = len(y)
        f = num(r"tone at exactly ([\d.]+) cycles", c); amin = num(r"amplitude at least ([\d.]+) \(", c); smax = num(r"it is at most ([\d.]+)\.", c)
        tt = np.arange(L); A = np.vstack([np.ones(L), np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        if float(np.hypot(coef[1], coef[2])) >= amin:
            r_pres = float(((A @ coef - y) ** 2).sum())
        else:
            w = amin * np.sin(2 * np.pi * f * tt + np.arctan2(coef[2], coef[1])); r_pres = float((((y - w) - (y - w).mean()) ** 2).sum())
        return {"present": chi_margin(r_pres, L, 3, smax, Q), "absent": chi_margin(float(((y - y.mean()) ** 2).sum()), L, 1, smax, Q)}
    if t == "T15_coincide":
        y = ser(it); L = len(y)
        ta = int(num(r"started in week (\d+)", c)); m = re.search(r"between week (\d+) and week (\d+)", c); c1, c2 = int(m.group(1)), int(m.group(2))
        lim = T15_SMIN - 3 * T15_SIG

        def ok(t0):
            r, s = t15_rss(y, t0)
            return AND([chi_margin(r, L, 2, T15_SIG, Q, tag=f"[t0={t0}]"), M(abs(s) - lim, lim, False, f"(|step| - {lim:g})/{lim:g} >= 0")],
                       f"min(chi2 margin, step margin) at t0={t0}")
        return {"campaign": ok(ta), "competitor": OR([ok(t0) for t0 in range(c1, c2 + 1)], f"max over t0 in [{c1},{c2}] of min(chi2 margin, step margin)")}
    raise ValueError(t)


def cands(it):
    opt = [(o.split(". ", 1)[0], o.split(". ", 1)[1]) for o in it["options"]]
    inv = {v: k for k, v in it["answer_opts"].items()}
    subs = [(L, txt) for L, txt in opt if txt != CANNOT]
    assert len(subs) == 2 and len([1 for _, t in opt if t == CANNOT]) == 1
    return [{"letter": L, "text": txt, "hyp": inv[txt]} for L, txt in subs]


# ------------------------------------------------------------------ holdout (fixed round-4 list) + pool
r4 = [json.loads(l) for l in open(R4)]
hold_ids = sorted(r["id"] for r in r4 if r["role"] == "gate" and r["template"] in HOLD_T)
assert len(hold_ids) == 120, len(hold_ids)
pool_ids = sorted(i for i, r in items.items() if r["template"] in POOL_T)
ctx_sha = {i: sha(items[i]["context"]) for i in items}
ser_sha = {i: sha(items[i]["series_text"]) for i in items}
hold_ctx, hold_ser = {ctx_sha[i] for i in hold_ids}, {ser_sha[i] for i in hold_ids}
drop_pool = {i: why for i in pool_ids for why in (["context shared with holdout"] if ctx_sha[i] in hold_ctx else []) +
             (["series shared with holdout"] if ser_sha[i] in hold_ser else [])}
P("pool", len(pool_ids), "holdout", len(hold_ids), "pool items dropped for holdout overlap:", len(drop_pool))
pool_ids = [i for i in pool_ids if i not in drop_pool]

rows, dis = {}, collections.defaultdict(list)
for i in pool_ids + hold_ids:
    it = items[i]; v = verify(it); cs = cands(it)
    field = {x["hyp"]: bool(x["consistent"]) for x in it["checks"]}
    for cnd in cs:
        cnd.update(v[cnd["hyp"]]); cnd["field_label"] = field[cnd["hyp"]]
        if cnd["label"] != cnd["field_label"]:
            dis[it["template"]].append(i)
        # sign audit: the label must follow the sign of the (unmasked) margin
        if cnd["valid"]:
            assert cnd["label"] == ((cnd["m_norm"] > 0) if cnd["strict"] else (cnd["m_norm"] >= 0)), i
    st = 2 * int(cs[0]["label"]) + int(cs[1]["label"])          # 0:00 1:01 2:10 3:11  (first char = candidate 1)
    rows[i] = {"id": i, "template": it["template"], "group": ctx_sha[i], "series_sha256": ser_sha[i], "context_sha256": ctx_sha[i],
               "candidates": cs, "joint_state": ["00", "01", "10", "11"][st], "y_und_field": int(not it["determinable"]),
               "n_series": len(it["series_text"]), "len": [len(v.split(",")) for v in it["series_text"].values()]}

# ------------------------------------------------------------------ internal dev: per template ~20% by background group, seed 42
rng = np.random.default_rng(42)
split_log = {}
for t in POOL_T:
    ids_t = [i for i in pool_ids if items[i]["template"] == t]
    groups = collections.defaultdict(list)
    for i in ids_t:
        groups[rows[i]["group"]].append(i)
    keys = sorted(groups); order = list(rng.permutation(len(keys)))
    dev, k = [], 0
    while k < len(order):
        dev += groups[keys[order[k]]]; k += 1
        labs = {c["label"] for i in dev for c in rows[i]["candidates"]}
        if len(dev) >= 0.2 * len(ids_t) and labs == {True, False}:
            break
    dev = set(dev)
    for i in ids_t:
        rows[i]["role"] = "idev" if i in dev else "train"
    tr_ser = {rows[i]["series_sha256"] for i in ids_t if i not in dev}
    ov = [i for i in dev if rows[i]["series_sha256"] in tr_ser]
    for i in ov:                                    # exact series duplicate across the boundary -> drop from idev
        rows[i]["role"] = "dropped_series_overlap"
    split_log[t] = {"n": len(ids_t), "groups": len(keys), "idev_groups": k, "idev_items": len(dev) - len(ov), "series_overlap_dropped": ov}
for i in hold_ids:
    rows[i]["role"] = "holdout"
for i in pool_ids:
    assert "role" in rows[i]
P("split:", json.dumps(split_log))
# boundary audit
by = collections.defaultdict(lambda: collections.defaultdict(set))
for r in rows.values():
    if r["role"] in ("train", "idev", "holdout"):
        by[r["role"]]["id"].add(r["id"]); by[r["role"]]["group"].add(r["group"]); by[r["role"]]["series"].add(r["series_sha256"])
aud = {f"{a}-{b}": {k: len(by[a][k] & by[b][k]) for k in ("id", "group", "series")} for a, b in (("train", "idev"), ("train", "holdout"), ("idev", "holdout"))}
P("boundary overlaps:", json.dumps(aud))
assert all(v == 0 for x in aud.values() for v in x.values())

# ------------------------------------------------------------------ margin audit
stat = {}
for t in POOL_T + HOLD_T:
    for role in ("train", "idev", "holdout"):
        rs = [r for r in rows.values() if r["template"] == t and r["role"] == role]
        if not rs:
            continue
        cs = [c for r in rs for c in r["candidates"]]
        stat[f"{t}|{role}"] = {"items": len(rs), "candidates": len(cs), "pos": sum(c["label"] for c in cs),
                               "margin_valid": sum(c["valid"] for c in cs), "masked": sum(not c["valid"] for c in cs),
                               "label_vs_field_disagree": sum(c["label"] != c["field_label"] for c in cs),
                               "joint": dict(collections.Counter(r["joint_state"] for r in rs)),
                               "m_norm_quantiles(5,25,50,75,95)": np.percentile([c["m_norm"] for c in cs], [5, 25, 50, 75, 95]).round(3).tolist(),
                               "target_abs>0.99": sum(1 for c in cs if c["valid"] and abs(c["target"]) > 0.99)}
P("margin audit:"); [P(" ", k, json.dumps(v)) for k, v in stat.items()]
n_train_valid = sum(c["valid"] for r in rows.values() if r["role"] == "train" for c in r["candidates"])
t_with = [t for t in POOL_T if stat[f"{t}|train"]["margin_valid"] > 0]
block = len(t_with) < 4 or n_train_valid < 500
P(f"continuous supervision: templates with valid margins {len(t_with)}/7, valid train candidates {n_train_valid} -> BLOCK={block}")
P("label vs field disagreements (items):", {t: sorted(set(v)) for t, v in dis.items()})

with open(f"{OUT}/items_r7.jsonl", "w") as f:
    for i in sorted(rows):
        f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
json.dump({"stat": stat, "block": block, "templates_with_margin": t_with, "n_train_valid": n_train_valid, "eps": EPS,
           "families": FAMILY, "disagree": {t: sorted(set(v)) for t, v in dis.items()}}, open(f"{EV}/margin_audit.json", "w"), indent=1)
json.dump({"split": split_log, "boundary_overlaps": aud, "dropped_pool": drop_pool, "generator_sha256": gen_hash, "item_bank_sha256": LOCK},
          open(f"{EV}/split_audit.json", "w"), indent=1)
ex = {}
for t in POOL_T + HOLD_T:
    r = next(r for r in rows.values() if r["template"] == t)
    ex[t] = [{k: c[k] for k in ("text", "label", "raw", "scale", "m_norm", "target", "valid", "strict", "formula")} for c in r["candidates"]]
json.dump(ex, open(f"{EV}/examples.json", "w"), indent=1)
open(f"{EV}/data7.txt", "w").write("\n".join(log) + "\n")
P("items_r7 sha256", shaf(f"{OUT}/items_r7.jsonl"))
