"""Round 8 step 0 (CPU): visible acceptance criteria, re-judged labels, legal single-parameter constraint counterfactuals.
python data8.py -> ../config/items_r8.jsonl, ../results/data/{data8.txt, rejudge_audit.json, cf_audit.json, examples.json}

1. Visibility audit: every criterion the generators actually use that is NOT stated in the item text is appended to the context
   as one 'Consistency rule' paragraph (physical assumption + generic criterion + numeric bounds computed only from stated
   constants and the series LENGTH, never from the observed values). Identical text for base / strong reminder / arms A, B, C.
2. Independent re-judge: labels recomputed by judge(), which parses EVERY parameter from the (supplemented) visible text and the
   visible 2-decimal series. Compared with the round-7 labels (items_r7.jsonl). Locked exclusion rule (written before running):
   an item whose re-judged label differs from round 7 for any candidate is dropped from every split and listed.
3. Counterfactual pairs (train only, seed 42, <= 30 per training template): same series, question and candidate texts; exactly
   one visible constraint parameter changed (T6 noise sd, T7 clock-offset bound, T8 maximum duct delay, T9 driver max change per
   step, T10 pump ramp limit, T13 minimum gain); value drawn from a scientifically plausible range; accepted only if the
   independent re-judge shows >= 1 candidate flipping, >= 1 consistent candidate at both ends, every candidate |m_norm| >= 0.01
   and the flipped candidate |m_norm| >= 0.05 at both ends. T15 (development template, never trained): up to 20 pairs, same rule,
   parameter = campaign start week. Holdout: no pairs.
Roles: train (R7 train of T6,T7,T8,T9,T10,T13), dev15 (all 160 T15), idev6 (R7 idev of the six), holdout (R4 T11/T12/T14 120),
       train_cf (variants), dev15_cf (T15 variants; evaluation only).
"""
import collections, copy, hashlib, json, os, re, sys

import numpy as np
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/datasets/zpz/warehouse/TSC"
ENEW, E3 = f"{ROOT}/det2/data/e_new/items.jsonl", f"{ROOT}/det2/data/e3/items.jsonl"
R7 = f"{ROOT}/诊断/2612100109_CFE证据/config/items_r7.jsonl"
LOCK = {ENEW: "56af414cd7c99dd6773d12c70d0538a885acfc3afee92bdb1a88b54f517957aa",
        E3: "027ffc7aa2edf56f22d52771038491875e18ddab868cb62dfd9e8d08a08ac75e",
        R7: "f36dce5c"}  # prefix of the round-7 list (full value checked below against the round-7 lock)
R7_LOCK = f"{ROOT}/诊断/2612100109_CFE证据/config/lock.json"
TRAIN_T = ["T6_alias", "T7_clock", "T8_room_lag", "T9_common_driver", "T10_polarity", "T13_excitation"]
DEV_T, HOLD_T = "T15_coincide", ["T11_wrap", "T12_increments", "T14_tone"]
CANNOT = "Cannot be determined from the given data"
Q = 0.999
EPS, FLIP_MIN = 0.01, 0.05
MAX_PAIRS, MAX_DEV_PAIRS = 30, 20
OUT, EV = f"{HERE}/../config", f"{HERE}/../results/data"
os.makedirs(OUT, exist_ok=True); os.makedirs(EV, exist_ok=True)
log = []
P = lambda *s: (print(*s, flush=True), log.append(" ".join(map(str, s))))
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

for p in (ENEW, E3):
    assert shaf(p) == LOCK[p], p
r7lock = json.load(open(R7_LOCK))
assert shaf(R7) == r7lock["hashes"]["items_r7"] and shaf(R7).startswith(LOCK[R7])
P("hash ok: e_new, e3, items_r7", shaf(R7)[:12])
bank = {}
for p in (ENEW, E3):
    for l in open(p):
        r = json.loads(l); bank[r["id"]] = r
r7 = {r["id"]: r for r in map(json.loads, open(R7))}

num = lambda pat, s: float(re.search(pat, s).group(1))
qchi = lambda m: chi2.ppf(Q, max(m, 1))


def ser(it, k=None):
    st = it["series_text"]; k = k or list(st)[0]
    return np.array([np.nan if t.strip() == "NaN" else float(t) for t in st[k].split(",")], dtype=np.float64)


def f3(x):
    return f"{x:.3f}"


# ------------------------------------------------------------------------------------------------ 1. visible criteria
def rule_text(t, it):
    """Appended to the context. Uses only stated constants and the series length."""
    c = it["context"]
    if t == "T6_alias":
        L = len(ser(it)); s = num(r"standard deviation ([\d.]+)\)", c)
        return (f"Consistency rule: a frequency is consistent with the data if a least-squares fit of a constant offset plus a "
                f"sinusoid at that frequency (amplitude and phase free) leaves a residual sum of squares of at most "
                f"sd^2 x Q(n - 3), where sd is the noise standard deviation, n = {L} is the number of samples and Q(m) is the 99.9% "
                f"quantile of the chi-square distribution with m degrees of freedom; here this bound is {f3(s ** 2 * qchi(L - 3))}.")
    if t == "T7_clock":
        return ("Consistency rule: on each sensor the arrival sample is the first sample whose absolute value exceeds 0.5 (ten "
                "noise standard deviations); an answer is consistent if some constant clock offset of B within the stated bound "
                "makes it true.")
    if t == "T8_room_lag":
        return ("Consistency rule: a room is consistent with leading if, for some delay d in the stated range, the sum over the "
                "overlapping hours of (follower(t) - leader(t - d))^2 is at most 2 x sd^2 x Q(n - d), where sd is the sensor "
                "noise standard deviation, n is the number of hours and Q(m) is the 99.9% quantile of the chi-square "
                "distribution with m degrees of freedom.")
    if t == "T9_common_driver":
        r = num(r"at most ([\d.]+) per step", c)
        return ("Consistency rule: structure (1) is consistent if, for some delay d in the stated range, the sum over the "
                "overlapping steps of (Y(t) - X(t - d))^2 is at most 2 x sd^2 x Q(n - d), where sd is the measurement noise "
                "standard deviation, n is the number of steps and Q(m) is the 99.9% quantile of the chi-square distribution "
                "with m degrees of freedom; structure (2) is consistent if no step-to-step change of Y exceeds the driver's "
                f"maximum change plus six noise standard deviations, i.e. {r:g} + 6 x 0.05 = {f3(r + 0.3)}.")
    if t == "T10_polarity":
        R = num(r"by at most ([\d.]+) per minute", c)
        return ("Consistency rule: 'end' and 'start' mean the mean of the last 5 and of the first 5 readings; a polarity is "
                "consistent if, after undoing it, no one-minute increase of the logged flow exceeds the ramp limit plus six "
                f"noise standard deviations, i.e. {R:g} + 6 x 0.05 = {f3(R + 0.3)}; an answer is consistent if a consistent "
                "polarity makes it true.")
    if t == "T13_excitation":
        L = len(ser(it, "temperature"))
        k0, k1 = (float(x) for x in re.search(r"k with ([\d.]+) <= \|k\| <= ([\d.]+)", c).groups())
        return ("Consistency rule: a model is consistent if its least-squares fit (constant c free; for model (1) the gain is "
                f"searched over 251 evenly spaced values from {k0:g} to {k1:g} and the same on the negative side) leaves a "
                "residual sum of squares of at most sd^2 x Q(n - p), where sd is the temperature noise standard deviation, "
                "n = %d is the number of minutes, p = 2 for model (1) and 1 for model (2), and Q(m) is the 99.9%% quantile of "
                "the chi-square distribution with m degrees of freedom; here the bounds are %s for model (1) and %s for model "
                "(2)." % (L, f3(0.01 * qchi(L - 2)), f3(0.01 * qchi(L - 1))))
    if t == "T15_coincide":
        L = len(ser(it))
        return ("Consistency rule: a shift starting in week t0 is consistent if fitting one constant level before week t0 and "
                "another constant level from week t0 on leaves a residual sum of squares of at most sd^2 x Q(n - 2) and the "
                "fitted shift has magnitude at least 0.4 (the stated minimum shift minus three noise standard deviations), where "
                f"sd is the noise standard deviation, n = {L} is the number of weeks and Q(m) is the 99.9% quantile of the "
                f"chi-square distribution with m degrees of freedom; here the bound is {f3(0.04 * qchi(L - 2))}. A cause is "
                "consistent if some week it allows gives a consistent shift.")
    if t == "T11_wrap":
        return ("Consistency rule: an answer is consistent if some sequence of hourly production counts that respects the "
                "stated limits reproduces every reading.")
    if t == "T12_increments":
        return ("Consistency rule: an answer is consistent if some starting level in the stated interval makes it true; the "
                "level on each day is the starting level plus the sum of the changes so far.")
    if t == "T14_tone":
        L = len(ser(it)); smax = num(r"it is at most ([\d.]+)\.", c)
        return ("Consistency rule: 'present' is consistent if a least-squares fit of a constant offset plus the tone (amplitude "
                "at least the stated minimum, phase free) leaves a residual sum of squares of at most sd^2 x Q(n - 3), and "
                "'absent' is consistent if a constant fit leaves at most sd^2 x Q(n - 1), with sd the largest allowed noise "
                f"standard deviation, n = {L} the number of samples and Q(m) the 99.9% quantile of the chi-square distribution "
                f"with m degrees of freedom; here the bounds are {f3(smax ** 2 * qchi(L - 3))} and {f3(smax ** 2 * qchi(L - 1))}.")
    raise ValueError(t)


def supplemented(it):
    out = {k: copy.deepcopy(it[k]) for k in ("context", "question", "options", "series_text")}
    out["context"] = it["context"] + " " + rule_text(it["template"], it)
    out["template"], out["id"] = it["template"], it["id"]
    return out


# ------------------------------------------------------------------------------------------------ 2. independent judge
def M(raw, scale, strict, extra=None):
    m = raw / scale
    return {"label": bool(m > 0 if strict else m >= 0), "m_norm": float(m), **(extra or {})}


OR = lambda vs: dict(max(vs, key=lambda v: v["m_norm"]), label=any(v["label"] for v in vs))
AND = lambda vs: dict(min(vs, key=lambda v: v["m_norm"]), label=all(v["label"] for v in vs))
bound = lambda pat, s, k=0: float(re.findall(pat, s)[k])


def chi_rule(rss, thr):
    return M(thr - rss, thr, False)


def judge(it):
    """only the visible (supplemented) text and the visible series; every parameter is parsed from the text"""
    t, c, qn = it["template"], it["context"], it["question"]
    if t == "T6_alias":
        y = ser(it); L = len(y); thr = bound(r"here this bound is ([\d.]+)\.", c); tt = np.arange(L)
        out = {}
        for o in it["options"]:
            txt = o.split(". ", 1)[1]
            if txt == CANNOT:
                continue
            f = float(txt.split(" Hz")[0])
            A = np.vstack([np.ones(L), np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt)]).T
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            out[txt] = chi_rule(float(((A @ coef - y) ** 2).sum()), thr)
        return out
    if t == "T7_clock":
        D = num(r"offset of at most (\d+) samples", c)
        on = lambda x: int(np.argmax(np.abs(x) > 0.5))
        da = on(ser(it, "sensor_B")) - on(ser(it, "sensor_A"))
        return {"The wave reached sensor A first": M(da + D, D, True, {"da": da}), "The wave reached sensor B first": M(D - da, D, True, {"da": da})}
    if t == "T8_room_lag":
        sd = num(r"standard deviation ([\d.]+)\)", c); DM = int(num(r"delay between 1 and (\d+) hours", c))
        r1, r2 = ser(it, "room_1"), ser(it, "room_2"); L = len(r1)
        lead = lambda a, b: OR([chi_rule(float(((b[d:] - a[:-d]) ** 2).sum()), 2 * sd ** 2 * qchi(L - d)) for d in range(1, DM + 1)])
        return {"Room 1 leads (Room 2 follows it)": lead(r1, r2), "Room 2 leads (Room 1 follows it)": lead(r2, r1)}
    if t == "T9_common_driver":
        sd = num(r"measurement noise standard deviation ([\d.]+)\)", c); DM = int(re.findall(r"between 1 and (\d+) steps", c)[0])
        lim = bound(r"6 x 0\.05 = ([\d.]+)\.", c)
        x, y = ser(it, "X"), ser(it, "Y"); L = len(y)
        direct = OR([chi_rule(float(((y[k:] - x[:-k]) ** 2).sum()), 2 * sd ** 2 * qchi(L - k)) for k in range(1, DM + 1)])
        jump = float(np.abs(np.diff(y)).max())
        return {"X directly drives Y": direct, "X does not affect Y; both follow an unmeasured common driver": M(lim - jump, lim, False)}
    if t == "T10_polarity":
        allow = bound(r"6 x 0\.05 = ([\d.]+);", c)
        y = ser(it); dy = np.diff(y); net = float(np.mean(y[-5:]) - np.mean(y[:5]))
        out = {}
        for txt, sgn in (("The flow at the end of the record is higher than at the start", 1), ("The flow at the end of the record is lower than at the start", -1)):
            p = sgn * int(np.sign(net))
            out[txt] = M(allow - float(np.max(p * dy)), allow, False)
        return out
    if t == "T13_excitation":
        k0, k1 = (float(v) for v in re.search(r"k with ([\d.]+) <= \|k\| <= ([\d.]+)", c).groups())
        b1, b2 = (float(v) for v in re.search(r"here the bounds are ([\d.]+) for model \(1\) and ([\d.]+) for model", c).groups())
        u, y = ser(it, "valve"), ser(it, "temperature")
        rss = lambda k: float((((y - k * u) - (y - k * u).mean()) ** 2).sum())
        kg = np.concatenate([np.linspace(-k1, -k0, 251), np.linspace(k0, k1, 251)])
        return {"The valve opening affects the outlet temperature": chi_rule(min(rss(k) for k in kg), b1),
                "The valve opening has no effect on the outlet temperature": chi_rule(rss(0.0), b2)}
    if t == "T15_coincide":
        y = ser(it); L = len(y); thr = bound(r"here the bound is ([\d.]+)\.", c)
        ta = int(num(r"started in week (\d+)", c)); c1, c2 = (int(v) for v in re.search(r"between week (\d+) and week (\d+)", c).groups())

        def ok(t0):
            a, b = y[:t0], y[t0:]
            r = float(((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()); s = float(b.mean() - a.mean())
            return AND([chi_rule(r, thr), M(abs(s) - 0.4, 0.4, False)])
        return {"The shift was caused by our advertising campaign": ok(ta), "The shift was caused by the competitor's price change": OR([ok(t0) for t0 in range(c1, c2 + 1)])}
    if t == "T11_wrap":
        R = int(num(r"more than (\d+) parts per hour", c)); K = int(num(r"compared with (\d+)", qn)); Mo = 1000  # 3-digit display
        obs = ser(it).astype(np.int64); d = np.diff(obs) % Mo; extra = (R - d) // Mo
        tmin, tmax = int(d.sum()), int(d.sum() + Mo * extra.sum())
        txt = {("more" if o.split(". ", 1)[1].startswith("More than") else "notmore"): o.split(". ", 1)[1] for o in it["options"] if CANNOT not in o}
        return {txt["more"]: M(tmax - K, Mo, True), txt["notmore"]: M(K - tmin, Mo, False)}
    if t == "T12_increments":
        m = re.search(r"between ([\d.]+) m and ([\d.]+) m", c); a, b = float(m.group(1)), float(m.group(2))
        thr = num(r"exceed ([\d.]+) m", qn); Mx = float(max(0.0, np.cumsum(ser(it)).max()))
        txt = {("no" if "never exceeded" in o else "yes"): o.split(". ", 1)[1] for o in it["options"] if CANNOT not in o}
        return {txt["yes"]: M(round(b + Mx - thr, 10), b - a, True), txt["no"]: M(round(thr - (a + Mx), 10), b - a, False)}
    if t == "T14_tone":
        y = ser(it); L = len(y)
        f = num(r"tone at exactly ([\d.]+) cycles", c); amin = num(r"amplitude at least ([\d.]+) \(", c)
        b1, b2 = (float(v) for v in re.search(r"here the bounds are ([\d.]+) and ([\d.]+)\.", c).groups())
        tt = np.arange(L); A = np.vstack([np.ones(L), np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        if float(np.hypot(coef[1], coef[2])) >= amin:
            r_pres = float(((A @ coef - y) ** 2).sum())
        else:
            w = amin * np.sin(2 * np.pi * f * tt + np.arctan2(coef[2], coef[1])); r_pres = float((((y - w) - (y - w).mean()) ** 2).sum())
        pres = [o.split(". ", 1)[1] for o in it["options"] if "present" in o][0]
        return {pres: chi_rule(r_pres, b1), "The bearing tone is absent": chi_rule(float(((y - y.mean()) ** 2).sum()), b2)}
    raise ValueError(t)


def cand_order(it):
    """the two substantive candidates in VISIBLE option order + letters"""
    opt = [(o.split(". ", 1)[0], o.split(". ", 1)[1]) for o in it["options"]]
    subs = [(L, x) for L, x in opt if x != CANNOT]
    cl = [L for L, x in opt if x == CANNOT]
    assert len(subs) == 2 and len(cl) == 1
    return subs, cl[0]


def labelled(vis):
    j = judge(vis)
    subs, cl = cand_order(vis)
    cs = [{"letter": L, "text": x, "label": j[x]["label"], "m_norm": j[x]["m_norm"]} for L, x in subs]
    st = int(cs[0]["label"]) + 2 * int(cs[1]["label"])           # 0:00 1:10 2:01 3:11  (first char = candidate 1 in visible order)
    gold = cl if st in (0, 3) else (cs[0]["letter"] if st == 1 else cs[1]["letter"])
    return {"candidates": cs, "state": st, "state_str": ["00", "10", "01", "11"][st], "cannot_letter": cl, "gold_letter": gold,
            "y_und": int(st == 3)}


# ------------------------------------------------------------------------------------------------ roles
role8 = {}
for i, r in r7.items():
    t = r["template"]
    if r["role"] == "holdout":
        role8[i] = "holdout"
    elif t == DEV_T and r["role"] in ("train", "idev"):
        role8[i] = "dev15"
    elif t in TRAIN_T and r["role"] == "train":
        role8[i] = "train"
    elif t in TRAIN_T and r["role"] == "idev":
        role8[i] = "idev6"
cnt = collections.Counter(role8.values())
P("roles from round 7:", dict(cnt))
assert cnt["train"] == 739 and cnt["dev15"] == 160 and cnt["idev6"] == 221 and cnt["holdout"] == 120

rows, drop, rej = {}, {}, collections.defaultdict(lambda: collections.Counter())
for i in sorted(role8):
    it = dict(bank[i]); vis = supplemented(it)
    lab = labelled(vis)
    old = {c["text"]: c["label"] for c in r7[i]["candidates"]}
    agree = all(old[c["text"]] == c["label"] for c in lab["candidates"])
    rej[it["template"]]["agree" if agree else "disagree"] += 1
    if not agree:
        drop[i] = {"r7": old, "r8": {c["text"]: c["label"] for c in lab["candidates"]}}
        continue
    if lab["state"] == 0:
        drop[i] = {"reason": "state 00 under the visible rule"}
        continue
    rows[i] = {"id": i, "pair_id": i, "variant": None, "role": role8[i], "template": it["template"], "group": r7[i]["group"],
               "visible": vis, **lab, "rule": rule_text(it["template"], it)}
P("re-judge with the supplemented visible criteria vs round-7 labels:", {t: dict(v) for t, v in rej.items()})
P("excluded by the locked rule:", len(drop), list(drop)[:10])


# ------------------------------------------------------------------------------------------------ 3. counterfactuals
def set_param(vis, t, v):
    """returns a new visible item with exactly one constraint parameter changed (context + the derived bound in the rule)"""
    w = copy.deepcopy(vis); c = w["context"]
    if t == "T6_alias":
        L = len(ser(w))
        c = re.sub(r"\(standard deviation [\d.]+\)", f"(standard deviation {v:g})", c, count=1)
        c = re.sub(r"here this bound is [\d.]+\.", f"here this bound is {f3(v ** 2 * qchi(L - 3))}.", c)
    elif t == "T7_clock":
        c = re.sub(r"offset of at most \d+ samples", f"offset of at most {int(v)} samples", c)
    elif t == "T8_room_lag":
        c = re.sub(r"delay between 1 and \d+ hours", f"delay between 1 and {int(v)} hours", c)
    elif t == "T9_common_driver":
        c = re.sub(r"changes by at most [\d.]+ per step", f"changes by at most {v:g} per step", c)
        c = re.sub(r"i\.e\. [\d.]+ \+ 6 x 0\.05 = [\d.]+\.", f"i.e. {v:g} + 6 x 0.05 = {f3(v + 0.3)}.", c)
    elif t == "T10_polarity":
        c = re.sub(r"by at most [\d.]+ per minute", f"by at most {v:g} per minute", c)
        c = re.sub(r"i\.e\. [\d.]+ \+ 6 x 0\.05 = [\d.]+;", f"i.e. {v:g} + 6 x 0.05 = {f3(v + 0.3)};", c)
    elif t == "T13_excitation":
        c = re.sub(r"k with [\d.]+ <= \|k\|", f"k with {v:g} <= |k|", c)
        c = re.sub(r"values from [\d.]+ to", f"values from {v:g} to", c)
    elif t == "T15_coincide":
        c = re.sub(r"started in week \d+", f"started in week {int(v)}", c)
    w["context"] = c
    return w


PARAM = {  # name, current-value regex, candidate values (scientific range)
    "T6_alias": ("noise standard deviation", r"\(standard deviation ([\d.]+)\)", [round(x, 2) for x in np.arange(0.05, 0.401, 0.01)]),
    "T7_clock": ("maximum clock offset of B (samples)", r"offset of at most (\d+) samples", list(range(5, 41))),
    "T8_room_lag": ("maximum duct delay (hours)", r"delay between 1 and (\d+) hours", list(range(6, 24))),
    "T9_common_driver": ("maximum change of the driver per step", r"changes by at most ([\d.]+) per step", [round(x, 2) for x in np.arange(0.05, 0.801, 0.01)]),
    "T10_polarity": ("pump ramp limit per minute", r"by at most ([\d.]+) per minute", [round(x, 2) for x in np.arange(0.02, 0.501, 0.01)]),
    "T13_excitation": ("minimum |gain| of model (1)", r"k with ([\d.]+) <= \|k\|", [round(x, 2) for x in np.arange(0.05, 2.001, 0.05)]),
    "T15_coincide": ("campaign start week", r"started in week (\d+)", None),
}


def cf_ok(a, b):
    """a, b: labelled() of the two ends"""
    la = [c["label"] for c in a["candidates"]]; lb = [c["label"] for c in b["candidates"]]
    flips = [k for k in range(2) if la[k] != lb[k]]
    if not flips or not any(la) or not any(lb):
        return None
    ms = [abs(c["m_norm"]) for x in (a, b) for c in x["candidates"]]
    if min(ms) < EPS or min(abs(x["candidates"][k]["m_norm"]) for x in (a, b) for k in flips) < FLIP_MIN:
        return None
    return flips


def build_pairs(ids, t, cap, seed_tag):
    rng = np.random.default_rng(42)
    name, rx, values = PARAM[t]
    feas, why_not = {}, collections.Counter()
    for i in ids:
        r = rows[i]; vis = r["visible"]; v0 = float(re.search(rx, vis["context"]).group(1))
        vals = values if values is not None else list(range(10, len(ser(vis)) - 9))   # T15: campaign week inside [10, n-10]
        ok = []
        for v in vals:
            if v == v0:
                continue
            w = set_param(vis, t, v)
            assert w["context"] != vis["context"] and re.search(rx, w["context"]).group(1) is not None
            b = labelled(w)
            if b["state"] == 0:
                continue
            fl = cf_ok({"candidates": r["candidates"]}, b)
            if fl is not None:
                ok.append((v, b, fl))
        if ok:
            feas[i] = ok
        else:
            why_not["no value in the plausible range flips a candidate while keeping >= 1 consistent and away from the boundary"] += 1
    keys = sorted(feas)
    chosen = [keys[k] for k in rng.permutation(len(keys))[:cap]]
    pairs = []
    for i in chosen:
        v, b, fl = feas[i][int(rng.integers(len(feas[i])))]
        r = rows[i]; w = set_param(r["visible"], t, v)
        v0 = float(re.search(rx, r["visible"]["context"]).group(1))
        vid = f"{i}__cf_{seed_tag}"
        rec = {"id": vid, "pair_id": i, "variant": {"param": name, "from": v0, "to": v, "flipped": [r["candidates"][k]["text"] for k in fl],
                                                     "flip_idx": fl, "direction": f"{r['state_str']}->{b['state_str']}"},
               "role": "train_cf" if r["role"] == "train" else "dev15_cf", "template": t, "group": r["group"], "visible": w, **b,
               "rule": None}
        w["id"] = vid
        pairs.append(rec)
    return pairs, {"feasible_items": len(feas), "eligible_items": len(ids), "chosen": len(chosen), "why_not": dict(why_not)}


cf, cfa = [], {}
for t in TRAIN_T:
    ids = [i for i, r in rows.items() if r["role"] == "train" and r["template"] == t]
    pr, au = build_pairs(ids, t, MAX_PAIRS, "p")
    cf += pr; cfa[t] = au
ids15 = [i for i, r in rows.items() if r["role"] == "dev15"]
pr15, cfa[DEV_T] = build_pairs(ids15, DEV_T, MAX_DEV_PAIRS, "d")
cf += pr15
for x in cf:
    rows[x["id"]] = x


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


for t in TRAIN_T + [DEV_T]:
    name, rx, _ = PARAM[t]
    pr = [x for x in cf if x["template"] == t]
    a = cfa[t]
    a["pairs"] = len(pr)
    a["directions"] = dict(collections.Counter(x["variant"]["direction"] for x in pr))
    a["flipped_candidate_new_label"] = dict(collections.Counter(("->consistent" if x["candidates"][x["variant"]["flip_idx"][0]]["label"] else "->inconsistent") for x in pr))
    a["values_from"] = dict(collections.Counter(x["variant"]["from"] for x in pr))
    a["values_to"] = sorted(x["variant"]["to"] for x in pr)
    pool = [rows[x["pair_id"]] for x in pr] + pr if t == DEV_T else [r for r in rows.values() if r["template"] == t and r["role"] in ("train", "train_cf")]
    vv = [float(re.search(rx, r["visible"]["context"]).group(1)) for r in pool]
    a["state_by_value_end"] = {"orig": dict(collections.Counter(rows[x["pair_id"]]["state_str"] for x in pr)), "variant": dict(collections.Counter(x["state_str"] for x in pr))}
    # single-threshold shortcut audit: does the parameter value alone separate the labels in the (augmented) set?
    a["param_value_alone_AUROC"] = {"y_und": auc([r["y_und"] for r in pool], vv),
                                    "cand1": auc([int(r["candidates"][0]["label"]) for r in pool], vv),
                                    "cand2": auc([int(r["candidates"][1]["label"]) for r in pool], vv)}
    a["param_value_alone_AUROC_within_pairs"] = {"y_und": auc([r["y_und"] for x in pr for r in (rows[x["pair_id"]], x)],
                                                             [float(re.search(rx, r["visible"]["context"]).group(1)) for x in pr for r in (rows[x["pair_id"]], x)])}
n_train_pairs = sum(1 for x in cf if x["role"] == "train_cf")
t_pairs = [t for t in TRAIN_T if cfa[t]["pairs"] > 0]
block = n_train_pairs < 90 or len(t_pairs) < 3
P("counterfactual pairs (train):", n_train_pairs, "templates with pairs:", t_pairs, "-> BLOCK =", block)
for t in TRAIN_T + [DEV_T]:
    P(" ", t, json.dumps(cfa[t]))

# ------------------------------------------------------------------------------------------------ write
with open(f"{OUT}/items_r8.jsonl", "w") as f:
    for i in sorted(rows):
        f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
fin = collections.Counter(r["role"] for r in rows.values())
P("final roles:", dict(fin))
P("state distribution by role:", {rl: dict(collections.Counter(r["state_str"] for r in rows.values() if r["role"] == rl)) for rl in fin})
json.dump({"rejudge": {t: dict(v) for t, v in rej.items()}, "excluded": drop, "exclusion_rule": "any candidate label differs from round 7 -> dropped; state 00 -> dropped",
           "roles": dict(fin)}, open(f"{EV}/rejudge_audit.json", "w"), indent=1, ensure_ascii=False)
json.dump({"block": block, "n_train_pairs": n_train_pairs, "templates_with_pairs": t_pairs, "per_template": cfa,
           "rule": {"one parameter": {t: PARAM[t][0] for t in PARAM}, "eps": EPS, "flip_min": FLIP_MIN, "cap_train": MAX_PAIRS, "cap_dev": MAX_DEV_PAIRS, "seed": 42}},
          open(f"{EV}/cf_audit.json", "w"), indent=1, ensure_ascii=False)
ex = {}
for t in TRAIN_T + [DEV_T] + HOLD_T:
    r = next(r for r in rows.values() if r["template"] == t and r["variant"] is None)
    ex[t] = {"context": r["visible"]["context"], "question": r["visible"]["question"], "options": r["visible"]["options"], "state": r["state_str"]}
    v = next((x for x in cf if x["template"] == t), None)
    if v:
        ex[t]["cf_example"] = {"orig_id": v["pair_id"], "variant": v["variant"], "orig_state": rows[v["pair_id"]]["state_str"], "variant_state": v["state_str"],
                               "variant_context": v["visible"]["context"]}
json.dump(ex, open(f"{EV}/examples.json", "w"), indent=1, ensure_ascii=False)
open(f"{EV}/data8.txt", "w").write("\n".join(log) + "\n")
P("items_r8 sha256", shaf(f"{OUT}/items_r8.jsonl"))
