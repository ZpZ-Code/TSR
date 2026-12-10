"""Round 9 controlled data family (CPU, float64, fixed seed).  python gen9.py -> ../config/items_r9.jsonl, ../results/data/*

Observation model (fully stated in the text): y_t = a_t * theta + b_t + e_t, theta in [-2, 2] constant, |e_t| <= eps_t;
a_t, b_t, eps_t, y_t visible for every time point; a_t != 0, |a_t| in [0.5, 2], b_t in [-1, 1], eps_t in [0.05, 0.5],
n = 8..24 time points. Question: theta <= tau or theta > tau (tau in [-1, 1]); third option 'cannot be determined'.
Local feasible set of time t: {theta : |y_t - a_t theta - b_t| <= eps_t} = [min, max of (y_t - b_t -+ eps_t)/a_t], clipped to
[-2, 2]. Global feasible set [L, U], L = max_t l_t, U = min_t u_t (computed from the SERIALISED 2-decimal values).
'theta <= tau' consistent <=> L <= tau ; 'theta > tau' consistent <=> U > tau.  Classes: le_only (U <= tau), gt_only (L > tau),
both (L <= tau < U) -> answer 'cannot be determined'. Boundary avoidance: |L - tau| >= 0.03 and |U - tau| >= 0.03; L <= U.
A GROUP shares a_t, b_t, eps_t, tau, n, the text and the option order; only y differs: one item per class (3 items).
Factors: sign of a fixed over time (F) / varying (V, both signs present); eps fixed over time (F) / varying (V, >= 0.1 spread).
Cells: train FF, VF, FV (80 train groups + 20 dev groups each); holdout VV (100 groups), locked before any training.
Option orders: the 6 permutations of (le, gt, cannot) cycled over the groups of each split (balanced letters).
Truth (local intervals, L, U, witnesses) is stored for losses / offline evaluation only, never put into the prompt.
"""
import collections, hashlib, itertools, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, EV = f"{HERE}/../config", f"{HERE}/../results/data"
os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
MARGIN, MAX_TRY_CLASS, MAX_TRY_GROUP = 0.03, 400, 200
CANNOT = "Cannot be determined from the given data"
CELLS = {"FF": ("F", "F"), "VF": ("V", "F"), "FV": ("F", "V"), "VV": ("V", "V")}
PLAN = [("train", "FF", 80), ("train", "VF", 80), ("train", "FV", 80), ("dev", "FF", 20), ("dev", "VF", 20), ("dev", "FV", 20), ("holdout", "VV", 100)]
r2 = lambda x: np.round(np.asarray(x, dtype=np.float64), 2) + 0.0
fmt = lambda v: f"{v:.2f}"


def intervals(a, b, y, eps):
    lo = (y - b - eps) / a; hi = (y - b + eps) / a
    l, u = np.minimum(lo, hi), np.maximum(lo, hi)
    return np.clip(l, -2, 2), np.clip(u, -2, 2), (l, u)


def judge(a, b, y, eps, tau):
    """analytic solver on the serialised values (upper bound / label check only)"""
    l, u, raw = intervals(a, b, y, eps)
    L, U = float(l.max()), float(u.min())
    return {"L": L, "U": U, "l": l.tolist(), "u": u.tolist(), "empty": L > U, "le": L <= tau, "gt": U > tau,
            "argL": int(l.argmax()), "argU": int(u.argmin()), "raw_outside_box": int(((raw[0] > 2) | (raw[1] < -2)).sum())}


def cls_of(j, tau):
    if j["empty"] or abs(j["L"] - tau) < MARGIN or abs(j["U"] - tau) < MARGIN:
        return None
    return "both" if (j["le"] and j["gt"]) else ("le_only" if j["le"] else ("gt_only" if j["gt"] else None))


def group_params(rng, sa, se):
    n = int(rng.integers(8, 25))
    mag = rng.uniform(0.5, 2.0, n)
    if sa == "F":
        sg = np.full(n, rng.choice([-1.0, 1.0]))
    else:
        while True:
            sg = rng.choice([-1.0, 1.0], n)
            if (sg > 0).any() and (sg < 0).any():
                break
    a = r2(sg * mag)
    b = r2(rng.uniform(-1, 1, n))
    if se == "F":
        eps = r2(np.full(n, rng.uniform(0.05, 0.5)))
    else:
        while True:
            eps = r2(rng.uniform(0.05, 0.5, n))
            if eps.max() - eps.min() >= 0.1:
                break
    tau = float(r2(rng.uniform(-1, 1)))
    assert np.all(np.abs(a) >= 0.5) and np.all(np.abs(a) <= 2) and np.all(eps >= 0.05) and np.all(eps <= 0.5)
    return n, a, b, eps, tau


def make_y(rng, n, a, b, eps, tau, want):
    for k in range(MAX_TRY_CLASS):
        if want == "le_only":
            th = rng.uniform(-2, tau - MARGIN)
        elif want == "gt_only":
            th = rng.uniform(tau + MARGIN, 2)
        else:
            th = rng.uniform(max(-2, tau - 0.5), min(2, tau + 0.5))
        s = rng.uniform(0, 1) if want != "both" else rng.uniform(0, 0.6)
        e = rng.uniform(-1, 1, n) * s * eps
        y = r2(a * th + b + e)
        j = judge(a, b, y, eps, tau)
        if cls_of(j, tau) == want:
            return y, th, e, j, k + 1
    return None


def text(n, a, b, eps, y, tau, order):
    ctx = ("A constant quantity theta is measured indirectly. At each time t the instrument reports y_t = a_t * theta + b_t + e_t, "
           "where the gain a_t and the offset b_t are known exactly and the error e_t is unknown but bounded: |e_t| <= eps_t, with "
           "the bound eps_t given for each time. It is known that -2 <= theta <= 2. Nothing else is known about theta or the errors. "
           f"The question is whether theta is at most {fmt(tau)} or greater than {fmt(tau)}.")
    lines = [f"t={t + 1}: a={fmt(a[t])}, b={fmt(b[t])}, y={fmt(y[t])}, eps={fmt(eps[t])}" for t in range(n)]
    opts_txt = {"le": f"theta is at most {fmt(tau)}", "gt": f"theta is greater than {fmt(tau)}", "cannot": CANNOT}
    options = [f"{'ABC'[k]}. {opts_txt[o]}" for k, o in enumerate(order)]
    return ctx, lines, options, {o: "ABC"[k] for k, o in enumerate(order)}


sha = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
rng = np.random.default_rng(20261210)
PERMS = list(itertools.permutations(["le", "gt", "cannot"]))
rows, fails, gid = [], collections.Counter(), 0
for split, cell, ngroups in PLAN:
    sa, se = CELLS[cell]
    done = 0
    order_cycle = [PERMS[k % 6] for k in range(ngroups)]
    order_cycle = [order_cycle[k] for k in rng.permutation(ngroups)]
    while done < ngroups:
        ok = None
        for tg in range(MAX_TRY_GROUP):
            n, a, b, eps, tau = group_params(rng, sa, se)
            ys = {}
            for want in ("le_only", "gt_only", "both"):
                r = make_y(rng, n, a, b, eps, tau, want)
                if r is None:
                    fails[f"{split}|{cell}|class_{want}"] += 1
                    break
                ys[want] = r
            if len(ys) == 3:
                ok = (n, a, b, eps, tau, ys); break
            fails[f"{split}|{cell}|group_rejected"] += 1
        if ok is None:
            raise SystemExit(f"BLOCK: could not generate group {split}/{cell} within {MAX_TRY_GROUP} group draws")
        n, a, b, eps, tau, ys = ok
        order = order_cycle[done]
        g = f"g{gid:04d}"; gid += 1
        for want, (y, th, e, j, tries) in ys.items():
            ctx, lines, options, letter = text(n, a, b, eps, y, tau, order)
            gold = letter["cannot"] if want == "both" else letter["le" if want == "le_only" else "gt"]
            vis = {"context": ctx, "lines": lines, "options": options}
            rows.append({"id": f"{g}_{want}", "group": g, "split": split, "cell": cell, "class": want, "n": n, "tau": tau,
                         "visible": vis, "nums": {"a": a.tolist(), "b": b.tolist(), "y": y.tolist(), "eps": eps.tolist()},
                         "letter_of": letter, "gold_letter": gold, "cannot_letter": letter["cannot"], "y_und": int(want == "both"),
                         "cand_labels": {"le": bool(j["le"]), "gt": bool(j["gt"])},
                         "truth": {"L": j["L"], "U": j["U"], "l": j["l"], "u": j["u"], "argL": j["argL"], "argU": j["argU"],
                                   "theta_witness": float(th), "e_witness": e.tolist(), "dist_boundary": min(abs(j["L"] - tau), abs(j["U"] - tau)),
                                   "tries": tries}, "input_sha256": sha(vis)})
        done += 1

# ------------------------------------------------------------------ audits
by_g = collections.defaultdict(list)
for r in rows:
    by_g[r["group"]].append(r)
aud = {"generator": "gen9.py seed 20261210", "fails": dict(fails), "max_tries": {"class": MAX_TRY_CLASS, "group": MAX_TRY_GROUP}}
# 1 analytic re-judge from the serialised text (parse the lines back)
mism = 0
for r in rows:
    P = [dict(kv.split("=") for kv in ln.split(": ", 1)[1].split(", ")) for ln in r["visible"]["lines"]]
    arr = {k: np.array([float(p[k]) for p in P]) for k in ("a", "b", "y", "eps")}
    tau = float(r["visible"]["context"].split("at most ")[1].split(" or")[0])
    j = judge(arr["a"], arr["b"], arr["y"], arr["eps"], tau)
    mism += cls_of(j, tau) != r["class"] or abs(j["L"] - r["truth"]["L"]) > 1e-12 or abs(j["U"] - r["truth"]["U"]) > 1e-12
aud["analytic_rejudge_from_text_mismatch"] = mism
# 2 group isolation: identical text except y; three distinct classes; nothing shared across groups / splits
same_text = all(len({(x["visible"]["context"], tuple(x["visible"]["options"]), tuple(ln.split(", y=")[0] + ln.split(", eps=")[1] for ln in x["visible"]["lines"]))
                     for x in v}) == 1 and sorted(x["class"] for x in v) == ["both", "gt_only", "le_only"] for v in by_g.values())
aud["groups_share_everything_but_y_and_have_three_classes"] = same_text
aud["text_only_max_correct_per_group"] = "1 of 3 (all three items of a group have identical non-y text and three different answers)"
hs = collections.defaultdict(set)
for r in rows:
    hs[r["split"]].add(r["input_sha256"])
aud["input_hash_overlap"] = {f"{x}-{y}": len(hs[x] & hs[y]) for x, y in (("train", "dev"), ("train", "holdout"), ("dev", "holdout"))}
aud["id_unique"] = len({r["id"] for r in rows}) == len(rows)
ctxs = collections.defaultdict(set)
for r in rows:
    ctxs[r["split"]].add(sha([r["nums"]["a"], r["nums"]["b"], r["nums"]["eps"], r["tau"]]))
aud["group_param_overlap"] = {f"{x}-{y}": len(ctxs[x] & ctxs[y]) for x, y in (("train", "dev"), ("train", "holdout"), ("dev", "holdout"))}
assert mism == 0 and same_text and aud["id_unique"] and all(v == 0 for v in aud["input_hash_overlap"].values())
# 3 balance / coverage
st = {}
for split in ("train", "dev", "holdout"):
    R = [r for r in rows if r["split"] == split]
    for cell in sorted({r["cell"] for r in R}):
        C = [r for r in R if r["cell"] == cell]
        db = np.array([r["truth"]["dist_boundary"] for r in C])
        st[f"{split}|{cell}"] = {"groups": len({r["group"] for r in C}), "items": len(C), "class": dict(collections.Counter(r["class"] for r in C)),
                                 "gold_letter": dict(collections.Counter(r["gold_letter"] for r in C)),
                                 "cannot_letter": dict(collections.Counter(r["cannot_letter"] for r in C)),
                                 "n_mean": float(np.mean([r["n"] for r in C])), "n_range": [min(r["n"] for r in C), max(r["n"] for r in C)],
                                 "near_boundary_<0.10": int((db < 0.10).sum()), "dist_boundary_quantiles": np.percentile(db, [0, 10, 50, 90]).round(3).tolist(),
                                 "width_U-L_quantiles_by_class": {c: np.percentile([r["truth"]["U"] - r["truth"]["L"] for r in C if r["class"] == c], [10, 50, 90]).round(3).tolist()
                                                                 for c in ("le_only", "gt_only", "both")},
                                 "argL_eq_argU": int(sum(r["truth"]["argL"] == r["truth"]["argU"] for r in C)),
                                 "mean_tries": float(np.mean([r["truth"]["tries"] for r in C]))}
aud["stats"] = st
with open(f"{OUT}/items_r9.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(f"{OUT}/groups_r9.tsv", "w") as f:
    f.write("group\tsplit\tcell\tn\ttau\titems\n")
    for g, v in by_g.items():
        f.write(f"{g}\t{v[0]['split']}\t{v[0]['cell']}\t{v[0]['n']}\t{v[0]['tau']}\t{','.join(x['id'] for x in v)}\n")
aud["items_r9_sha256"] = hashlib.sha256(open(f"{OUT}/items_r9.jsonl", "rb").read()).hexdigest()
json.dump(aud, open(f"{EV}/data_audit.json", "w"), indent=1)
ex = {c: next(r for r in rows if r["class"] == c and r["cell"] == "FF") for c in ("le_only", "gt_only", "both")}
json.dump({c: {"id": r["id"], "context": r["visible"]["context"], "lines": r["visible"]["lines"], "options": r["visible"]["options"],
               "gold": r["gold_letter"], "truth": {k: r["truth"][k] for k in ("L", "U")}} for c, r in ex.items()}, open(f"{EV}/examples.json", "w"), indent=1)
print(json.dumps({k: v for k, v in aud.items() if k != "stats"}, indent=1))
for k, v in st.items():
    print(k, json.dumps(v))
