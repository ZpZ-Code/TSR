"""Analysis of SF-1 runs. python analyze.py res/timeomni4b.jsonl res/qwen35_27b.jsonl
Invalid / truncated answers count as wrong. Paired bootstrap over groups (1000, seed 0), stratified by task."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METHODS = ["A", "B", "C", "D"]


def load(items, path):
    recs = [json.loads(l) for l in open(path)]
    model = recs[0]["model"]
    pred = defaultdict(dict)        # method -> id -> record
    for r in recs:
        for i in r["ids"]:
            pred[r["method"]][i] = dict(pred=r["pred"], finish=r["finish"], n_out=r["n_out_tokens"],
                                        reused=len(r["ids"]) > 1 and i != r["key"], key=r["key"], shared=len(r["ids"]))
    return model, recs, pred


def group_table(items, P):
    """per method: array [48 groups, 5 versions] of correct (bool) and pred letters"""
    groups = sorted({it["group"] for it in items})
    gi = {g: k for k, g in enumerate(groups)}
    corr, let = {}, {}
    for m in P:
        c = np.zeros((len(groups), 5), bool); l = np.full((len(groups), 5), "", object)
        for it in items:
            p = P[m].get(it["id"])
            if p is None:
                continue
            a, b = gi[it["group"]], it["version"] - 1
            l[a, b] = p["pred"] or "?"
            c[a, b] = p["pred"] == it["gold_letter"]
        corr[m], let[m] = c, l
    return groups, corr, let


def stats(c, l):
    """c, l: [G,5]. returns dict of group-level metric vectors (mean over groups = metric)"""
    agree = lambda i, j: (l[:, i] == l[:, j]) & (l[:, i] != "?")
    return {
        "acc": c.mean(1), "acc_v1": c[:, 0], "acc_v2": c[:, 1], "acc_v3": c[:, 2], "acc_v4": c[:, 3], "acc_v5": c[:, 4],
        "agree_v1v2": agree(0, 1), "agree_v1v3": agree(0, 2), "agree_v1v4": agree(0, 3),
        "both_v1v2": c[:, 0] & c[:, 1], "both_v1v3": c[:, 0] & c[:, 2], "both_v1v4": c[:, 0] & c[:, 3],
        "both_v1v5": c[:, 0] & c[:, 4], "all5": c.all(1),
        "same_wrong_v1v2": agree(0, 1) & ~c[:, 0], "same_wrong_v1v3": agree(0, 2) & ~c[:, 0],
        "drop_v1_v23": c[:, 0].astype(float) - (c[:, 1].astype(float) + c[:, 2]) / 2,
        "drop_v1_v4": c[:, 0].astype(float) - c[:, 3],
    }


def boot(vec_fn, tasks, B=1000, seed=0):
    """vec_fn(idx) -> scalar; resample groups within each task"""
    rng = np.random.default_rng(seed)
    idx_by = [np.where(tasks == t)[0] for t in ("R", "V")]
    vals = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by])
        vals.append(vec_fn(idx))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main(paths):
    items = [json.loads(l) for l in open(ROOT / "config/items_sf1.jsonl")]
    out = {}
    md = []
    for path in paths:
        model, recs, P = load(items, path)
        groups, corr, let = group_table(items, P)
        tasks = np.array([g[0] for g in groups])
        res = {"n_records": len(recs)}
        # generation accounting
        acc = {}
        for m in sorted({r["method"] for r in recs}):
            rs = [r for r in recs if r["method"] == m]
            acc[m] = dict(n_generations=len(rs), max_tokens=rs[0]["max_tokens"], thinking=rs[0]["think"],
                          truncated=sum(r["finish"] == "length" for r in rs),
                          invalid_not_truncated=sum(r["pred"] is None and r["finish"] != "length" for r in rs),
                          mean_out_tokens=round(float(np.mean([r["n_out_tokens"] for r in rs])), 1),
                          median_out_tokens=float(np.median([r["n_out_tokens"] for r in rs])),
                          max_out_tokens=max(r["n_out_tokens"] for r in rs),
                          items_covered=sum(len(r["ids"]) for r in rs))
        res["generation"] = acc
        # main metrics
        S = {m: stats(corr[m], let[m]) for m in METHODS if m in corr}
        res["overall"] = {m: {k: float(v.mean()) for k, v in S[m].items()} for m in S}
        for t in ("R", "V"):
            res[f"task_{t}"] = {m: {k: float(v[tasks == t].mean()) for k, v in S[m].items()} for m in S}
        for nf in (True, False):
            near = np.array([next(it["near"] for it in items if it["group"] == g) for g in groups])
            res["near" if nf else "far"] = {m: {k: float(v[near == nf].mean()) for k, v in S[m].items()
                                                if k.startswith("acc")} for m in S}
        # confidence intervals
        ci = {}
        for m in S:
            for k in ("acc", "acc_v1", "drop_v1_v23", "drop_v1_v4", "agree_v1v2", "agree_v1v3", "agree_v1v4",
                      "both_v1v5", "all5"):
                v = S[m][k].astype(float)
                ci[f"{m}.{k}"] = [float(v.mean())] + boot(lambda ix: v[ix].mean(), tasks)
        for m2 in ("C", "D"):
            for k in ("acc", "all5", "acc_v1", "acc_v4", "acc_v5"):
                if m2 in S:
                    d = S[m2][k].astype(float) - S["B"][k].astype(float)
                    ci[f"{m2}-B.{k}"] = [float(d.mean())] + boot(lambda ix: d[ix].mean(), tasks)
        d = S["B"]["acc"].astype(float) - S["A"]["acc"].astype(float)
        ci["B-A.acc"] = [float(d.mean())] + boot(lambda ix: d[ix].mean(), tasks)
        res["bootstrap_ci95"] = ci
        # sampling-noise floor: B v1 vs Brep v1
        if "Brep" in P:
            v1 = [it for it in items if it["version"] == 1]
            same = [P["B"][it["id"]]["pred"] == P["Brep"][it["id"]]["pred"] and P["B"][it["id"]]["pred"] is not None for it in v1]
            bothc = [P["B"][it["id"]]["pred"] == it["gold_letter"] == P["Brep"][it["id"]]["pred"] for it in v1]
            res["noise_floor_B_v1_vs_reseed"] = dict(agree=float(np.mean(same)), both_correct=float(np.mean(bothc)),
                                                     acc_rep=float(np.mean([P["Brep"][it["id"]]["pred"] == it["gold_letter"] for it in v1])))
        # per-item predictions (local, small)
        rows = []
        for it in items:
            row = dict(id=it["id"], group=it["group"], task=it["task"], version=it["version"], near=it["near"],
                       gold=it["gold_letter"], ratio=round(it["ratio"], 4))
            for m in list(METHODS) + ["Brep"]:
                if it["id"] in P.get(m, {}):
                    p = P[m][it["id"]]
                    row[m] = p["pred"]; row[f"{m}_finish"] = p["finish"]; row[f"{m}_tok"] = p["n_out"]
                    if m in ("C", "D"):
                        row[f"{m}_reused_from"] = p["key"] if p["reused"] else None
            rows.append(row)
        (ROOT / "results/preds").mkdir(parents=True, exist_ok=True)
        with open(ROOT / f"results/preds/{model}_preds.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        out[model] = res
        # markdown
        md.append(f"## {model}\n")
        md.append("| 方法 | 生成数 | 截断 | 无效 | 平均输出 token |\n|---|---|---|---|---|")
        for m, a in acc.items():
            md.append(f"| {m} | {a['n_generations']} | {a['truncated']} | {a['invalid_not_truncated']} | {a['mean_out_tokens']} |")
        md.append("\n| 方法 | 任务 | v1 | v2 | v3 | v4 | v5 | 全部 | 一致 v1v2 | 一致 v1v3 | 一致 v1v4 | 两端对 v1v2 | 两端对 v1v3 | 两端对 v1v4 | 翻转两端对 v1v5 | 五题全对 |")
        md.append("|" + "---|" * 16)
        for m in S:
            for scope in ("overall", "task_R", "task_V"):
                r = res[scope][m]
                md.append(f"| {m} | {scope.replace('task_', '')} | " + " | ".join(f"{r[k]:.3f}" for k in (
                    "acc_v1", "acc_v2", "acc_v3", "acc_v4", "acc_v5", "acc", "agree_v1v2", "agree_v1v3", "agree_v1v4",
                    "both_v1v2", "both_v1v3", "both_v1v4", "both_v1v5", "all5")) + " |")
        md.append("\n| 指标 | 点估计 | 95% CI |\n|---|---|---|")
        for k, (pt, lo, hi) in ci.items():
            md.append(f"| {k} | {pt:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
        if "noise_floor_B_v1_vs_reseed" in res:
            md.append(f"\n采样噪声地板（B 在 v1 上换种子重跑）：{res['noise_floor_B_v1_vs_reseed']}\n")
    json.dump(out, open(ROOT / "results/metrics.json", "w"), indent=1, ensure_ascii=False)
    (ROOT / "results/summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:])
