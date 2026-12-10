"""Unit tests that must pass before training (round 7).
python test_cfe.py                    -> synthetic-cache tests (CPU): masking / padding invariance, candidate swap, null memory,
                                         memory sensitivity, loss masking, parameter matching
python test_cfe.py --cache C --items I -> the same tests on the real cache (first items) + cache/items consistency
Alignment tests (value spans, overlap weights, text prompt) run in test_align.py with the real tokenizer.
"""
import argparse, json, os, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from batch7 import Store  # noqa: E402
from cfe import build, loss_fn, n_params, readout_width  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache"); ap.add_argument("--items"); ap.add_argument("--out")
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda" if (a.cache and torch.cuda.is_available()) else "cpu"
res = {}


def synth(n_items=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    nv = [int(torch.randint(20, 90, (1,), generator=g)) for _ in range(n_items)]
    nq = [int(torch.randint(30, 60, (1,), generator=g)) for _ in range(2 * n_items)]
    nc = [int(torch.randint(3, 12, (1,), generator=g)) for _ in range(2 * n_items)]
    cum = lambda xs: torch.tensor([0] + torch.tensor(xs).cumsum(0).tolist())
    return {"ids": [f"x{i}" for i in range(n_items)], "V": torch.randn(sum(nv), 2560, generator=g).half(),
            "VF": torch.randn(sum(nv), 16, generator=g), "VS": torch.randint(0, 2, (sum(nv),), generator=g),
            "voff": cum(nv), "QT": torch.randn(sum(nq), 2560, generator=g).half(), "qoff": cum(nq),
            "CT": torch.randn(sum(nc), 2560, generator=g).half(), "coff": cum(nc)}


cache = torch.load(a.cache, weights_only=False) if a.cache else synth()
if a.cache:
    rows = [json.loads(l) for l in open(a.items)]
    rows = [r for r in rows if r["role"] in ("train", "idev", "holdout")]
    assert [r["id"] for r in rows] == cache["ids"], "cache order != items_r7 order"
    for r, n in zip(rows, range(len(rows))):
        assert cache["voff"][n + 1] - cache["voff"][n] == sum(r["len"]), r["id"]
    res["cache_items_consistent"] = True
    sub = {k: cache[k] for k in cache}
    S = Store(cache, dev)
else:
    S = Store(cache, dev)
W = readout_width()
arms = {k: build(k, 0, W).to(dev).eval() for k in "ACD"}
P = {k: n_params(m) for k, m in arms.items()}
res["params"] = P
res["param_match_C_vs_A"] = abs(P["C"] / P["A"] - 1) <= 0.10
N = 4
with torch.no_grad():
    for k, m in arms.items():
        # 1) padding invariance: each candidate alone vs inside a padded batch
        alone = torch.cat([m(S.batch([r]))[0] for r in range(2 * N)])
        batched = m(S.batch(list(range(2 * N))))[0]
        res[f"{k}_padding_maxdiff"] = float((alone - batched).abs().max())
        # 2) candidate swap: order of the two candidates of an item (and of items in the batch) does not change any score
        order = [1, 0, 3, 2, 5, 4, 7, 6]
        sw = m(S.batch(order))[0]
        res[f"{k}_swap_maxdiff"] = float((sw - batched[order]).abs().max())
        # 3) memory sensitivity: replace every item's memory by another item's memory
        rep = m(S.batch(list(range(2 * N)), mem_of={i: (i + 1) % N for i in range(N)}))[0]
        res[f"{k}_memory_replacement_maxdiff"] = float((rep - batched).abs().max())
        nul = m(S.batch(list(range(2 * N)), null_mem=True))[0]
        res[f"{k}_null_memory_maxdiff"] = float((nul - batched).abs().max())
tol = 1e-4
ok = all(res[f"{k}_padding_maxdiff"] < tol and res[f"{k}_swap_maxdiff"] < tol for k in "ACD")
ok &= res["D_memory_replacement_maxdiff"] == 0.0 and res["D_null_memory_maxdiff"] == 0.0      # D never sees values
ok &= res["A_memory_replacement_maxdiff"] > 1e-6 and res["C_memory_replacement_maxdiff"] > 1e-6
# 4) loss masking: Huber term only over valid margins, zero when none, absent for B
s = torch.tensor([0.3, -1.0, 2.0]); y = torch.tensor([1.0, 0.0, 1.0]); t = torch.tensor([0.5, 0.0, 0.9])
v = torch.tensor([True, False, True])
_, _, hub = loss_fn("A", s, y, t, v)
ref = torch.nn.functional.huber_loss(torch.tanh(s[[0, 2]]), t[[0, 2]], delta=0.2)
res["huber_masked_ok"] = bool(torch.allclose(hub, ref))
res["huber_none_zero"] = float(loss_fn("A", s, y, t, torch.zeros(3, dtype=torch.bool))[2]) == 0.0
res["B_no_huber"] = bool(torch.allclose(loss_fn("B", s, y, t, v)[0], torch.nn.functional.binary_cross_entropy_with_logits(s, y)))
ok &= res["huber_masked_ok"] and res["huber_none_zero"] and res["B_no_huber"] and res["param_match_C_vs_A"]
res["readout_width"] = W
res["PASS"] = bool(ok)
print(json.dumps(res, indent=1))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
sys.exit(0 if ok else 1)
