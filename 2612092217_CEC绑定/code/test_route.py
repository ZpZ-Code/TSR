"""Pre-training unit tests for the v0.2 routing (CPU). Uses cached h of 4 GATE items and the frozen head.
python test_route.py CACHE_DIR OUT_JSON   -> exit 1 on failure
"""
import itertools, json, os, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec2 import CEC2, EPS, build, collate, n_params, role_adapter_width, route, route_matrix, to_letters, visible_perm  # noqa

cache_dir, out = sys.argv[1], sys.argv[2]
head = torch.load(os.path.join(cache_dir, "head.pt"))
w, W3 = head["w_norm"].float(), head["W3"].float()
gate = torch.load(os.path.join(cache_dir, "cache_gate.pt"))
ids = sorted(gate)[:4]
Dp, Dm, info = route_matrix(w, W3)
C3 = torch.eye(3) - 1.0 / 3
res = {"route_matrix": info}
R = lambda x: torch.sqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
letters = lambda x: (x / R(x) * (1 + w)) @ W3.T              # FP32 frozen read-out (RMSNorm + lm_head rows)

# 1 all 6 permutations, random non-zero role messages, real h (FP32)
g = torch.Generator().manual_seed(0)
H = torch.stack([gate[i]["h"].float() for i in ids])
e1 = e2 = 0.0
for perm in itertools.permutations(range(3)):
    P = torch.tensor([perm] * len(ids))
    r_role = torch.randn(len(ids), 3, generator=g) * 2
    delta, r_letter = route(r_role, P, H, Dp)
    rc = r_letter @ C3.T
    e1 = max(e1, float(((delta @ Dm.T) / R(H) - rc).abs().max()))
    lhs = letters(H + delta) @ C3.T
    rhs = (R(H) / R(H + delta)) * (letters(H) @ C3.T + rc)
    e2 = max(e2, float((lhs - rhs).abs().max()))
res["perm6_max_abs_Ddelta_over_R_minus_C3r"] = e1
res["perm6_max_abs_identity_error"] = e2

# 2 swap c1/c2 with synchronised mapping (float64, random non-zero model)
m = build("A", Dp).double().eval()
for mm in (m.rc, m.ru):
    torch.nn.init.normal_(mm[-1].weight, std=0.5, generator=g); torch.nn.init.normal_(mm[-1].bias, std=0.5, generator=g)
rows = [gate[i] for i in ids]
b = {k: (v.double() if v.is_floating_point() else v) for k, v in collate(rows).items()}
bs = dict(b, c=b["c"].flip(1), perm=b["perm"][:, [1, 0, 2]])
with torch.no_grad():
    d1, a1 = m(b)
    d2, a2 = m(bs)
res["swap"] = {"p10_vs_p01": float((a1["p"][:, 1] - a2["p"][:, 2]).abs().max()),
               "p00_p11": float((a1["p"][:, [0, 3]] - a2["p"][:, [0, 3]]).abs().max()),
               "role_messages_swapped": float((a1["r_role"] - a2["r_role"][:, [1, 0, 2]]).abs().max()),
               "letter_r_unchanged": float((a1["r_letter"] - a2["r_letter"]).abs().max()),
               "delta_unchanged": float((d1 - d2).abs().max())}
# 3 moving the cannot role moves its increment
moved = []
for k, i in enumerate(ids):
    p0 = visible_perm(gate[i]["options"])
    for target in range(3):
        if target == p0[2]:
            continue
        p1 = list(p0)
        j = p1.index(target)
        p1[j], p1[2] = p1[2], target                         # cannot now at 'target'
        bb = {kk: v[k:k + 1] for kk, v in b.items()}
        bb["perm"] = torch.tensor([p1])
        with torch.no_grad():
            _, a = m(bb)
        moved.append(float((a["r_letter"][0, target] - a["r_role"][0, 2]).abs()))
res["cannot_move_increment_follows_maxabs"] = max(moved)
# 4 synthetic routing reachability (no labels): one role high -> that role's letter wins (FP32, real h)
reach = {}
for role in range(3):
    ok = tot = 0
    for perm in itertools.permutations(range(3)):
        P = torch.tensor([perm] * len(ids))
        r_role = torch.zeros(len(ids), 3); r_role[:, role] = 10.0
        delta, _ = route(r_role, P, H, Dp)
        am = letters(H + delta).argmax(-1)
        ok += int((am == P[:, role]).sum()); tot += len(ids)
    reach[["cand1", "cand2", "cannot"][role]] = [ok, tot]
res["synthetic_reachability_r=10"] = reach
# 5 zero init and parameter counts
with torch.no_grad():
    d0, _ = build("A", Dp)(collate(rows))
res["zero_init_delta_maxabs"] = float(d0.abs().max())
nA = n_params(CEC2(Dp))
HC, nC = role_adapter_width(nA, Dp)
res["params"] = {"A": nA, "B": nA, "C": nC, "H_C": HC, "C_rel_diff": (nC - nA) / nA, "D": 1}
ok = (info["finite"] and info["Dp_finite"] and e1 <= 1e-4 and max(res["swap"].values()) < 1e-10
      and res["cannot_move_increment_follows_maxabs"] < 1e-12 and all(a == b_ for a, b_ in reach.values())
      and res["zero_init_delta_maxabs"] == 0 and abs(res["params"]["C_rel_diff"]) <= 0.10)
res["PASS"] = bool(ok)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
