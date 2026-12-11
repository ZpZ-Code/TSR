"""Round SF-1 generator: two scientific time-series threshold tasks x 24 groups x 5 versions = 240 items.

Task R (rate):   temperature readings at irregular times; heating rate of an interval = dT/dt between consecutive readings;
                 question: does the max interval rate exceed the limit r*?          truth: max_i dT_i/dt_i > r*
Task V (volume): flow readings at irregular times; delivered volume = trapezoidal rule over all intervals;
                 question: does the delivered volume exceed V*?                    truth: sum (Q_i+Q_i+1)/2 dt_i > V*
Versions per group (same number of points, same template, same option order):
  v1 original units                                  R: degC, min, degC/min       V: L/min, min, L
  v2 equivalent value-unit change                    R: degF, min, degF/min       V: mL/min, min, mL
  v3 equivalent value + time unit change             R: degF, s,   degF/s         V: m3/h,  h,   m3
  v4 real scale change, relation preserved (v1 units) R: dT*ky, t*kt, r*·ky/kt     V: Q*kq, t*kt, V*·kq·kt
  v5 real physical change that flips the label (v1 units): either magnitudes or observation times rescaled
Every rendering is exact decimal arithmetic (Fractions); labels are recomputed from the serialized text by verify.py.
Three renderings per item: raw (methods A, B), std = standard units degC/min or L/min (method C),
nondim = s=(t-t0)/tau, R: theta=(T-T0)/(r* tau), V: phi=Q tau/V*, limit = 1 (method D).
"""
import json, random, sys
from fractions import Fraction as F
from pathlib import Path

SEED = 20261210
N_PTS = 8
OUT = Path(__file__).resolve().parent.parent / "config"
NEAR = (F(3, 100), F(15, 100))       # |ratio - 1| band for near-threshold groups
FAR = (F(30, 100), F(90, 100))       # far groups: ratio in [1.3, 1.9] or [0.1, 0.7] (checked as |r-1|)
OPT = {"R": ["A. Yes, the limit is exceeded in at least one interval.", "B. No, the limit is not exceeded in any interval."],
       "V": ["A. Yes, the delivered volume exceeds the threshold.", "B. No, the delivered volume does not exceed the threshold."]}
V4_R = [(F(10), F(1)), (F(1, 10), F(1)), (F(100), F(5)), (F(1, 10), F(1, 2)), (F(20), F(2)), (F(1, 2), F(10)),
        (F(100), F(1)), (F(1, 20), F(1, 10))]
V4_V = [(F(10), F(1)), (F(1, 10), F(1)), (F(100), F(2)), (F(1, 100), F(1, 2)), (F(10), F(5)), (F(1, 2), F(10)),
        (F(1000), F(1)), (F(1, 20), F(4))]


def dec_places(x, mx=8):
    for d in range(mx + 1):
        if (x * 10 ** d).denominator == 1:
            return d
    raise ValueError(f"not a short decimal: {x}")


def fmt(x, d):
    q = x * 10 ** d
    assert q.denominator == 1, (x, d)
    q = int(q); s = "-" if q < 0 else ""; q = abs(q)
    return s + (f"{q // 10 ** d}.{q % 10 ** d:0{d}d}" if d else str(q))


def fmt_list(xs):
    d = max(dec_places(x) for x in xs)
    return [fmt(x, d) for x in xs]


def rnd(x, d):
    """round a Fraction to d decimals (half away from zero) -> Fraction"""
    q = x * 10 ** d
    n = int(abs(q) + F(1, 2)) * (1 if q >= 0 else -1)
    return F(n, 10 ** d)


def fmt_sig(x, d=4):
    return fmt(rnd(x, d), d)


# ---------------- truth functions (exact) ----------------
def max_rate(t, T):
    return max((T[i + 1] - T[i]) / (t[i + 1] - t[i]) for i in range(len(t) - 1))


def trap(t, Q):
    return sum((Q[i] + Q[i + 1]) / 2 * (t[i + 1] - t[i]) for i in range(len(t) - 1))


def ratio(task, t, y, thr):
    return (max_rate(t, y) if task == "R" else trap(t, y)) / thr


def in_band(r, band):
    return band[0] <= abs(r - 1) <= band[1]


# ---------------- renderings ----------------
UNITS = {("R", "C_min"): ("°C", "min"), ("R", "F_min"): ("°F", "min"), ("R", "F_s"): ("°F", "s"),
         ("V", "L_min"): ("L/min", "min", "L"), ("V", "mL_min"): ("mL/min", "min", "mL"), ("V", "m3_h"): ("m³/h", "h", "m³")}


def render_R(t, T, thr, Tu, tu, note=""):
    ts, Ts, th = fmt_list(t), fmt_list(T), fmt_list([thr])[0]
    ctx = ("A temperature sensor on an industrial device records the readings below (the readings are not evenly spaced in "
           f"time). The safety specification limits the heating rate to {th} {Tu}/{tu}. The heating rate over an interval is the "
           "temperature change between two consecutive readings divided by the time between them." + note)
    lines = [f"t = {a} {tu}: T = {b} {Tu}" for a, b in zip(ts, Ts)]
    q = f"Does the heating rate over any interval between two consecutive readings exceed {th} {Tu}/{tu}?"
    return ctx, lines, q


def render_V(t, Q, thr, Qu, tu, Vu, note=""):
    ts, Qs, th = fmt_list(t), fmt_list(Q), fmt_list([thr])[0]
    ctx = ("A flow meter on a pipe records the volumetric flow rate at the times below (the readings are not evenly spaced in "
           "time). The volume delivered between the first and the last reading is computed with the trapezoidal rule: for each "
           "interval between two consecutive readings, add the average of its two flow rates multiplied by the interval length. "
           f"The batch is complete if the delivered volume exceeds {th} {Vu}." + note)
    lines = [f"t = {a} {tu}: Q = {b} {Qu}" for a, b in zip(ts, Qs)]
    q = f"Using the trapezoidal rule, does the volume delivered between the first and the last reading exceed {th} {Vu}?"
    return ctx, lines, q


def render_nondim(task, t, y, thr, d=4):
    tau = t[-1] - t[0]
    s = [(x - t[0]) / tau for x in t]
    if task == "R":
        z = [(x - y[0]) / (thr * tau) for x in y]
        ctx = ("A temperature sensor on an industrial device records the readings below (the readings are not evenly spaced in "
               "time). The data are given in dimensionless form: s is the elapsed time divided by the total observation time, "
               "and θ is the temperature rise above the first reading divided by (rate limit × total observation time). In these "
               "units the safety limit on the heating rate equals 1. The dimensionless heating rate over an interval is the change "
               "of θ between two consecutive readings divided by the change of s between them.")
        lines = [f"s = {fmt_sig(a, d)}: θ = {fmt_sig(b, d)}" for a, b in zip(s, z)]
        q = "Does the dimensionless heating rate over any interval between two consecutive readings exceed 1?"
    else:
        z = [x * tau / thr for x in y]
        ctx = ("A flow meter on a pipe records the volumetric flow rate at the times below (the readings are not evenly spaced in "
               "time). The data are given in dimensionless form: s is the elapsed time divided by the total observation time, and "
               "φ is the flow rate multiplied by the total observation time and divided by the volume threshold. In these units the "
               "volume threshold equals 1. The dimensionless delivered volume is computed with the trapezoidal rule: for each "
               "interval between two consecutive readings, add the average of its two φ values multiplied by the change of s.")
        lines = [f"s = {fmt_sig(a, d)}: φ = {fmt_sig(b, d)}" for a, b in zip(s, z)]
        q = "Using the trapezoidal rule, does the dimensionless delivered volume between the first and the last reading exceed 1?"
    return ctx, lines, q


# ---------------- group generation ----------------
def gen_R_base(rng, side_A, near):
    band = NEAR if near else FAR
    for _ in range(10000):
        dt = [F(rng.randint(1, 6)) for _ in range(N_PTS - 1)]
        thr = F(rng.randint(60, 400), 100)                       # 0.60 .. 4.00 degC/min
        r = F(rng.uniform(float(band[0]), float(band[1]))).limit_denominator(1000)
        r = 1 + r if side_A else 1 - r
        R = r * thr
        k = rng.randrange(N_PTS - 1)
        rates = []
        for j in range(N_PTS - 1):
            if j == k:
                rates.append(R)
            elif rng.random() < 0.15:
                rates.append(-R * F(rng.uniform(0.1, 0.4)).limit_denominator(100))
            else:
                rates.append(R * F(rng.uniform(0.15, 0.8)).limit_denominator(100))
        T0 = F(rng.randint(180, 350), 10)
        t, T = [F(0)], [T0]
        for j in range(N_PTS - 1):
            t.append(t[-1] + dt[j]); T.append(T[-1] + rnd(rates[j] * dt[j], 1))
        ra = ratio("R", t, T, thr)
        if (ra > 1) == side_A and in_band(ra, band):
            return t, T, thr
    raise RuntimeError("R base")


def gen_V_base(rng, side_A, near):
    band = NEAR if near else FAR
    for _ in range(10000):
        dt = [F(6 * rng.randint(1, 5)) for _ in range(N_PTS - 1)]
        q = rng.uniform(5, 40); Q = []
        for _ in range(N_PTS):
            Q.append(F(max(10, round(q * 10)), 10)); q = min(60, max(1.5, q * rng.uniform(0.6, 1.5)))
        t = [F(0)]
        for d in dt:
            t.append(t[-1] + d)
        vol = trap(t, Q)
        r = F(rng.uniform(float(band[0]), float(band[1]))).limit_denominator(1000)
        r = 1 + r if side_A else 1 - r
        thr = rnd(vol / r, 1)
        ra = ratio("V", t, Q, thr)
        if (ra > 1) == side_A and in_band(ra, band):
            return t, Q, thr
    raise RuntimeError("V base")


def make_v5(rng, task, t, y, thr, near, mech):
    """real physical change flipping the label; same units and point count; target ratio on the opposite side, same band"""
    band = NEAR if near else FAR
    r0 = ratio(task, t, y, thr)
    for _ in range(5000):
        dlt = F(rng.uniform(float(band[0]) + 0.01, float(band[1]) - 0.01)).limit_denominator(1000)
        tgt = 1 - dlt if r0 > 1 else 1 + dlt                    # opposite side, same near/far band
        if mech == "magnitude":
            f = tgt / r0
            if task == "R":
                y2 = [y[0]] + [y[0] + rnd(f * (x - y[0]), 1) for x in y[1:]]
            else:
                y2 = [max(F(1, 10), rnd(f * x, 1)) for x in y]
            t2 = list(t)
        else:                                                   # observation times change
            g = r0 / tgt if task == "R" else tgt / r0
            t2 = [t[0]] + [rnd(g * x, 1) for x in t[1:]]
            y2 = list(y)
            if any(t2[i + 1] <= t2[i] for i in range(len(t2) - 1)):
                continue
        ra = ratio(task, t2, y2, thr)
        if (ra > 1) != (r0 > 1) and in_band(ra, band):
            return t2, y2
    raise RuntimeError("v5")


def build_group(rng, task, gi, side_A, near, mech, k4):
    if task == "R":
        t, T, thr = gen_R_base(rng, side_A, near)
        ky, kt = k4
        T0n = F(rng.randint(150, 400), 10)
        vers = {
            1: dict(t=t, y=T, thr=thr, units="C_min"),
            2: dict(t=t, y=[x * F(9, 5) + 32 for x in T], thr=thr * F(9, 5), units="F_min"),
            3: dict(t=[x * 60 for x in t], y=[x * F(9, 5) + 32 for x in T], thr=thr * F(9, 5) / 60, units="F_s"),
            4: dict(t=[x * kt for x in t], y=[T0n + ky * (x - T[0]) for x in T], thr=thr * ky / kt, units="C_min"),
        }
    else:
        t, Q, thr = gen_V_base(rng, side_A, near)
        kq, kt = k4
        vers = {
            1: dict(t=t, y=Q, thr=thr, units="L_min"),
            2: dict(t=t, y=[x * 1000 for x in Q], thr=thr * 1000, units="mL_min"),
            3: dict(t=[x / 60 for x in t], y=[x * F(6, 100) for x in Q], thr=thr / 1000, units="m3_h"),
            4: dict(t=[x * kt for x in t], y=[x * kq for x in Q], thr=thr * kq * kt, units="L_min"),
        }
    t5, y5 = make_v5(rng, task, vers[1]["t"], vers[1]["y"], thr, near, mech)
    vers[5] = dict(t=t5, y=y5, thr=thr, units=vers[1]["units"])
    gid = f"{task}{gi:02d}"
    items = []
    for v, d in vers.items():
        t_, y_, th_ = d["t"], d["y"], d["thr"]
        ra = ratio(task, t_, y_, th_)
        std = to_std(task, d["units"], t_, y_, th_)
        if task == "R":
            raw = render_R(t_, y_, th_, *UNITS[(task, d["units"])])
            stdr = render_R(*std, "°C", "min", note=" (All quantities have been converted to standard units: temperature in °C, time in min.)")
        else:
            raw = render_V(t_, y_, th_, *UNITS[(task, d["units"])])
            stdr = render_V(*std, "L/min", "min", "L", note=" (All quantities have been converted to standard units: flow rate in L/min, time in min, volume in L.)")
        nd = render_nondim(task, *std)
        label = "A" if ra > 1 else "B"
        items.append(dict(
            id=f"{gid}_v{v}", group=gid, task=task, version=v, near=near, v5_mechanism=mech,
            v4_scale=[str(k4[0]), str(k4[1])], units=d["units"], gold_letter=label, ratio=float(ra),
            options=OPT[task],
            raw=dict(context=raw[0], lines=raw[1], question=raw[2]),
            std=dict(context=stdr[0], lines=stdr[1], question=stdr[2]),
            nondim=dict(context=nd[0], lines=nd[1], question=nd[2]),
            exact=dict(t=[str(x) for x in t_], y=[str(x) for x in y_], thr=str(th_)),
            heuristics=heuristics(task, t_, y_, th_)))
    return items


def to_std(task, units, t, y, thr):
    """convert exact values to the standard units (degC/min or L/min, min, L)"""
    if units in ("C_min", "L_min"):
        return t, y, thr
    if units == "F_min":
        return t, [(x - 32) * F(5, 9) for x in y], thr * F(5, 9)
    if units == "F_s":
        return [x / 60 for x in t], [(x - 32) * F(5, 9) for x in y], thr * F(5, 9) * 60
    if units == "mL_min":
        return t, [x / 1000 for x in y], thr / 1000
    if units == "m3_h":
        return [x * 60 for x in t], [x / F(6, 100) for x in y], thr * 1000
    raise ValueError(units)


def heuristics(task, t, y, thr):
    """labels a shortcut would give (audit only)"""
    if task == "R":
        dT = [y[i + 1] - y[i] for i in range(len(y) - 1)]
        dt = [t[i + 1] - t[i] for i in range(len(t) - 1)]
        overall = (y[-1] - y[0]) / (t[-1] - t[0])
        jmax = max(range(len(dT)), key=lambda i: dT[i])
        return {"overall_avg_rate": "A" if overall > thr else "B",
                "largest_jump_interval": "A" if dT[jmax] / dt[jmax] > thr else "B",
                "argmax_rate_is_largest_jump": int(max(range(len(dT)), key=lambda i: dT[i] / dt[i]) == jmax)}
    left = sum(y[i] * (t[i + 1] - t[i]) for i in range(len(t) - 1))
    meanxdur = sum(y) / len(y) * (t[-1] - t[0])
    return {"left_riemann": "A" if left > thr else "B", "mean_reading_x_duration": "A" if meanxdur > thr else "B"}


def main():
    rng = random.Random(SEED)
    items = []
    for task in ("R", "V"):
        k4s = V4_R if task == "R" else V4_V
        cells = [(sa, nr) for sa in (True, False) for nr in (True, False)] * 6         # 24 groups: 6 per (label, near/far)
        rng.shuffle(cells)
        for gi, (sa, nr) in enumerate(cells):
            mech = "magnitude" if gi % 2 == 0 else "time"
            items += build_group(rng, task, gi, sa, nr, mech, k4s[gi % len(k4s)])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "items_sf1.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(len(items), "items ->", OUT / "items_sf1.jsonl")


if __name__ == "__main__":
    main()
