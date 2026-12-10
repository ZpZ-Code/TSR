"""Numerical unit tests (CPU, float64): candidate-swap symmetry of CEC, zero-init delta, parameter counts.
python test_symmetry.py  -> prints JSON; exit code 1 on failure"""
import json, sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cec import CEC, SharedAdapter, adapter_width_matching, build, n_params, N_PF, D_MODEL

torch.manual_seed(0)
B, S = 5, 37
b = {"E": torch.randn(B, S, D_MODEL, dtype=torch.float64) * 3, "pf": torch.randn(B, S, N_PF, dtype=torch.float64),
     "sid": torch.randint(0, 2, (B, S)), "mask": torch.ones(B, S, dtype=torch.bool),
     "q": torch.randn(B, D_MODEL, dtype=torch.float64), "c": torch.randn(B, 2, D_MODEL, dtype=torch.float64)}
b["mask"][0, 30:] = False
res = {}
m = build("A").double().eval()
d0, a0 = m(b)
res["zero_init_delta_maxabs"] = float(d0.abs().max())
torch.nn.init.normal_(m.out[-1].weight, std=0.02); torch.nn.init.normal_(m.out[-1].bias, std=0.02)
d1, a1 = m(b)
bs = dict(b, c=b["c"].flip(1))
d2, a2 = m(bs)
p1, p2 = a1["p"], a2["p"]
res["swap_p10_vs_p01"] = float((p1[:, 1] - p2[:, 2]).abs().max())
res["swap_p01_vs_p10"] = float((p1[:, 2] - p2[:, 1]).abs().max())
res["swap_p00"] = float((p1[:, 0] - p2[:, 0]).abs().max())
res["swap_p11"] = float((p1[:, 3] - p2[:, 3]).abs().max())
res["swap_m"] = float((a1["m"] - a2["m"]).abs().max())
res["swap_delta"] = float((d1 - d2).abs().max())
res["nonzero_delta_maxabs"] = float(d1.abs().max())
# padding invariance: extra padded memory must not change the output
bp = {k: v for k, v in b.items()}
bp["E"] = torch.cat([b["E"], torch.randn(B, 4, D_MODEL, dtype=torch.float64)], 1)
bp["pf"] = torch.cat([b["pf"], torch.randn(B, 4, N_PF, dtype=torch.float64)], 1)
bp["sid"] = torch.cat([b["sid"], torch.zeros(B, 4, dtype=torch.long)], 1)
bp["mask"] = torch.cat([b["mask"], torch.zeros(B, 4, dtype=torch.bool)], 1)
res["padding_invariance_delta"] = float((m(bp)[0] - d1).abs().max())
nA = n_params(CEC())
HC, nC = adapter_width_matching(nA)
res.update(params_A=nA, params_B=nA, H_C=HC, params_C=nC, params_C_rel_diff=(nC - nA) / nA)
ok = (res["zero_init_delta_maxabs"] == 0 and max(res[k] for k in res if k.startswith("swap_")) < 1e-10
      and res["nonzero_delta_maxabs"] > 0 and res["padding_invariance_delta"] < 1e-10 and abs(res["params_C_rel_diff"]) <= 0.10)
res["PASS"] = bool(ok)
print(json.dumps(res, indent=1))
if len(sys.argv) > 1:
    json.dump(res, open(sys.argv[1], "w"), indent=1)
sys.exit(0 if ok else 1)
