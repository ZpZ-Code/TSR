"""Step 1: integrity checks + one refit of the round-2 fixed probes (240 e_new -> 240 e3), full-precision outputs.
python repro.py --out <evidence dir>
Writes repro_predictions.npz, repro_predictions.csv (17 significant digits), repro_check.json/.txt.
Round-2 artefacts are only read.
"""
import argparse, json, os, sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, R2, fit_predict, load  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
lock = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "lock.json")))
sample, items, feats, texts, struct, num, problems = load(lock)
log = {"integrity_problems": problems}
if problems:
    json.dump(log, open(os.path.join(a.out, "repro_check.json"), "w"), indent=1)
    sys.exit("integrity problems -> stop: " + "; ".join(problems))
tr = np.array([s["role"] == "train" for s in sample]); dg = ~tr
y = np.array([s["y_und"] for s in sample])
configs = {k: ("dense", v) for k, v in feats.items()}
configs["tfidf_textonly"] = ("text", texts)
configs["structural"] = ("dense", struct)
configs["majority"] = ("const", None)
dec, prob = {}, {}
for name, (kind, X) in configs.items():
    Xa = X if X is not None else np.zeros((len(sample), 1))
    d, p, nc = fit_predict(kind, Xa[tr], y[tr], Xa[dg])
    dec[name], prob[name] = d, p
    log.setdefault("convergence_warnings", {})[name] = nc

# compare with round 2
old = json.load(open(f"{R2}/evidence/probe/results.json"))
csv = [l.rstrip("\n").split(",") for l in open(f"{R2}/evidence/probe/predictions_diag.csv")]
head, rows = csv[0], csv[1:]
dg_ids = [s["id"] for s, m in zip(sample, dg) if m]
assert [r[0] for r in rows] == dg_ids, "row order differs from sample_list diag order"
yd = y[dg]
cmp = {}
for name in configs:
    c = head.index(name)
    p6 = np.array([float(r[c]) for r in rows])
    auc_dec = roc_auc_score(yd, dec[name]) if name != "majority" else 0.5
    auc_prob = roc_auc_score(yd, prob[name]) if name != "majority" else 0.5
    auc_old = old["final_diag"][name]["ALL240"]["pooled"]["AUROC"]
    ap_dec = average_precision_score(yd, dec[name]) if name != "majority" else 0.5
    ap_old = old["final_diag"][name]["ALL240"]["pooled"]["AUPRC"]
    auc_6 = roc_auc_score(yd, p6) if name != "majority" else 0.5
    cmp[name] = {"max_abs_prob_diff_vs_6dec_csv": float(np.abs(prob[name] - p6).max()),
                 "AUROC_logit": auc_dec, "AUROC_prob_full_precision": auc_prob, "AUROC_round2_results_json": auc_old,
                 "AUROC_from_6dec_csv": auc_6, "AUROC_logit_minus_round2": auc_dec - auc_old,
                 "AP_logit": ap_dec, "AP_round2": ap_old, "AP_logit_minus_round2": ap_dec - ap_old,
                 "n_prob_ties_in_6dec_csv": int(len(p6) - len(np.unique(p6))),
                 "n_prob_ties_full_precision": int(len(prob[name]) - len(np.unique(prob[name])))}
log["comparison_ALL240"] = cmp
np.savez(os.path.join(a.out, "repro_predictions.npz"), ids=np.array(dg_ids), y_und=yd,
         **{f"dec__{k}": v for k, v in dec.items()}, **{f"prob__{k}": v for k, v in prob.items()})
with open(os.path.join(a.out, "repro_predictions.csv"), "w") as f:
    cols = list(configs)
    f.write("id,template,y_und," + ",".join(f"dec:{c},prob:{c}" for c in cols) + "\n")
    tmpl = [s["template"] for s, m in zip(sample, dg) if m]
    for k, i in enumerate(dg_ids):
        f.write(f"{i},{tmpl[k]},{yd[k]}," + ",".join(f"{dec[c][k]:.17g},{prob[c][k]:.17g}" for c in cols) + "\n")
json.dump(log, open(os.path.join(a.out, "repro_check.json"), "w"), indent=1)
lines = ["config | AUROC(logit) | AUROC r2 json | diff | AUROC from 6-dec CSV | AP(logit) | AP r2 | max|dprob| vs CSV | ties CSV/full"]
for n, c in cmp.items():
    lines.append(f"{n} | {c['AUROC_logit']:.6f} | {c['AUROC_round2_results_json']:.6f} | {c['AUROC_logit_minus_round2']:+.2e} | "
                 f"{c['AUROC_from_6dec_csv']:.6f} | {c['AP_logit']:.6f} | {c['AP_round2']:.6f} | {c['max_abs_prob_diff_vs_6dec_csv']:.2e} | "
                 f"{c['n_prob_ties_in_6dec_csv']}/{c['n_prob_ties_full_precision']}")
open(os.path.join(a.out, "repro_check.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines)); print("integrity problems:", problems, "| conv warnings:", log["convergence_warnings"])
