"""Offline math verifier: recompute every label from the SERIALIZED text only (exact Fractions), check unit equivalence,
canonical-rendering collapse, margins, balance and shortcut audits. Writes results/data_audit.json."""
import json, re, sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUM = r"(-?\d+(?:\.\d+)?)"


def parse(rend, task, nondim=False):
    if nondim:
        rx = re.compile(rf"^s = {NUM}: (?:θ|φ) = {NUM}$")
        thr = F(1)
    else:
        rx = re.compile(rf"^t = {NUM} (\S+): (?:T|Q) = {NUM} (\S+)$")
        thr = F(re.search(rf"exceed {NUM} ", rend["question"]).group(1))
        assert re.search(rf"\b{re.escape(str(rend['question'].split('exceed ')[1].split(' ')[0]))}\b", rend["context"])
    t, y = [], []
    for ln in rend["lines"]:
        m = rx.match(ln); assert m, ln
        g = m.groups()
        t.append(F(g[0])); y.append(F(g[1] if nondim else g[2]))
    assert all(t[i + 1] > t[i] for i in range(len(t) - 1))
    return t, y, thr


def value(task, t, y):
    if task == "R":
        return max((y[i + 1] - y[i]) / (t[i + 1] - t[i]) for i in range(len(t) - 1))
    return sum((y[i] + y[i + 1]) / 2 * (t[i + 1] - t[i]) for i in range(len(t) - 1))


def main():
    items = [json.loads(l) for l in open(ROOT / "config/items_sf1.jsonl")]
    out = {"n_items": len(items), "errors": []}
    err = out["errors"]
    margins = defaultdict(list)
    for it in items:
        for key in ("raw", "std", "nondim"):
            t, y, thr = parse(it[key], it["task"], key == "nondim")
            r = value(it["task"], t, y) / thr
            lab = "A" if r > 1 else "B"
            if lab != it["gold_letter"]:
                err.append(f"{it['id']} {key} label {lab} != {it['gold_letter']}")
            margins[key].append(float(abs(r - 1)))
            if len(t) != 8:
                err.append(f"{it['id']} {key} n={len(t)}")
        # exact ratio from text must equal stored ratio for raw (no rounding in raw/std)
        t, y, thr = parse(it["raw"], it["task"])
        if abs(float(value(it["task"], t, y) / thr) - it["ratio"]) > 1e-12:
            err.append(f"{it['id']} raw ratio mismatch")
    groups = defaultdict(dict)
    for it in items:
        groups[it["group"]][it["version"]] = it
    for g, vs in groups.items():
        labs = [vs[v]["gold_letter"] for v in range(1, 6)]
        if len(set(labs[:4])) != 1 or labs[4] == labs[0]:
            err.append(f"{g} label pattern {labs}")
        if len({vs[v]["std"]["context"] + "|".join(vs[v]["std"]["lines"]) + vs[v]["std"]["question"] for v in (1, 2, 3)}) != 1:
            err.append(f"{g} std v1-v3 not identical")
        if len({vs[v]["nondim"]["context"] + "|".join(vs[v]["nondim"]["lines"]) for v in (1, 2, 3, 4)}) != 1:
            err.append(f"{g} nondim v1-v4 not identical")
        # physical equivalence of v2/v3 with v1 from text: convert back exactly
        task = vs[1]["task"]
        t1, y1, th1 = parse(vs[1]["raw"], task)
        for v in (2, 3):
            t, y, th = parse(vs[v]["raw"], task)
            u = vs[v]["units"]
            if u == "F_min":
                t, y, th = t, [(x - 32) * F(5, 9) for x in y], th * F(5, 9)
            elif u == "F_s":
                t, y, th = [x / 60 for x in t], [(x - 32) * F(5, 9) for x in y], th * F(5, 9) * 60
            elif u == "mL_min":
                y, th = [x / 1000 for x in y], th / 1000
            elif u == "m3_h":
                t, y, th = [x * 60 for x in t], [x / F(6, 100) for x in y], th * 1000
            if (t, y, th) != (t1, y1, th1):
                err.append(f"{g} v{v} not physically equivalent to v1")
        # v4: same relation after exact rescale (dimensionless ratio identical)
        t4, y4, th4 = parse(vs[4]["raw"], task)
        if value(task, t4, y4) / th4 != value(task, t1, y1) / th1:
            err.append(f"{g} v4 ratio differs")
        # template / option order / length identity across the 5 versions
        if len({tuple(vs[v]["options"]) for v in range(1, 6)}) != 1:
            err.append(f"{g} options differ")
    # balance and audits
    v1 = [it for it in items if it["version"] == 1]
    out["balance_v1"] = {t: Counter((it["gold_letter"], "near" if it["near"] else "far") for it in v1 if it["task"] == t) for t in "RV"}
    out["balance_v1"] = {t: {f"{a}_{b}": n for (a, b), n in c.items()} for t, c in out["balance_v1"].items()}
    out["balance_all"] = {t: dict(Counter(it["gold_letter"] for it in items if it["task"] == t)) for t in "RV"}
    out["min_margin"] = {k: min(v) for k, v in margins.items()}
    out["min_margin_near"] = min(abs(it["ratio"] - 1) for it in items if it["near"])
    out["max_margin_near"] = max(abs(it["ratio"] - 1) for it in items if it["near"])
    out["min_margin_far"] = min(abs(it["ratio"] - 1) for it in items if not it["near"])
    aud = defaultdict(lambda: [0, 0])
    for it in items:
        for k, v in it["heuristics"].items():
            if k == "argmax_rate_is_largest_jump":
                aud[k][0] += v; aud[k][1] += 1
            else:
                aud[k][0] += v == it["gold_letter"]; aud[k][1] += 1
    out["shortcut_agreement_with_gold"] = {k: f"{a}/{b}" for k, (a, b) in aud.items()}
    lens = defaultdict(list)
    for it in items:
        lens[it["task"]].append(len(it["raw"]["context"]) + sum(map(len, it["raw"]["lines"])) + len(it["raw"]["question"]))
    out["raw_char_len"] = {t: [min(v), max(v)] for t, v in lens.items()}
    out["n_unique_inputs"] = {
        "raw": len(items),
        "std": len({it["std"]["context"] + "|".join(it["std"]["lines"]) for it in items}),
        "nondim": len({it["nondim"]["context"] + "|".join(it["nondim"]["lines"]) for it in items})}
    out["ok"] = not err
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results/data_audit.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    sys.exit(0 if not err else 1)


if __name__ == "__main__":
    main()
