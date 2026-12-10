"""Summarise the post-hoc joint-path diagnostic: results/diag/diag_all.json.gz (all runs, copied from A3) -> results/diag/summary.json + markdown table
python diag_summary.py
"""
import gzip, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = f"{HERE}/../results/diag"
runs = json.load(gzip.open(f"{R}/diag_all.json.gz", "rt"))
out, lines = {}, ["| 变体 | 优化 | 训练末轮 CE | dev CE（选中轮） | dev AUROC | GATE AUROC | GATE 可判定联合准确率 | GATE CE |", "|---|---|---|---|---|---|---|---|"]
f = lambda v: f"{np.mean(v):.3f} ({min(v):.3f}–{max(v):.3f})"
for opt in ("locked", "fast"):
    for var in ("A", "A_nomem", "A_shuf", "B"):
        rs = [r for r in runs if r["variant"] == var and r["opt"] == opt]
        if not rs:
            continue
        g = lambda k, part: [r["at_selected"][part][k] for r in rs]
        e = {"n_seeds": len(rs), "final_train_ce": [r["final_epoch"]["train"]["ce"] for r in rs], "dev_ce": g("ce", "dev"),
             "dev_auroc": g("cand_AUROC", "dev"), "gate_auroc": g("cand_AUROC", "gate"), "gate_det_joint": g("det_joint_acc", "gate"),
             "gate_ce": g("ce", "gate"), "selected_epoch": [r["selected_epoch"] for r in rs]}
        out[f"{var}|{opt}"] = e
        lines.append(f"| {var} | {opt} | {f(e['final_train_ce'])} | {f(e['dev_ce'])} | {f(e['dev_auroc'])} | {f(e['gate_auroc'])} | {f(e['gate_det_joint'])} | {f(e['gate_ce'])} |")
out["prior_entropy"] = {"train": 1.039, "dev": 1.012, "gate": 1.039}
json.dump(out, open(f"{R}/summary.json", "w"), indent=1)
open(f"{R}/summary_table.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
