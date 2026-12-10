"""Round 9 smoke tests before training (train / dev items only; holdout never touched).
python smoke9.py --model M --items config/items_r9.jsonl --out DIR
 1 path off + original weights untouched == base model (input_ids path), bit-identical full logits
 2 positions: line-end tokens decode to the end of each observation line; slot after the last line, before question/options
 3 causality: perturbing the slot or later tokens leaves the line-end L16 states and the local intervals unchanged
 4 no label input: corrupting every truth field of the item leaves token ids and all outputs bit-identical
 5 injection reaches the answer: a forced non-zero delta at the slot moves the answer logits (zero-init delta = slot only)
 6 module unit tests (A and B): empty set kept (A), single point, padding/mask invariance, permutation invariance
 7 one optimizer step per arm config: finite grads, unfrozen original weights change, frozen weights bit-identical
 8 memory / time on the longest training item for A, B, C configs
"""
import argparse, copy, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nfw9 import FSSU, LETTER_IDS, READ, UNFREEZE, Runner, layout, trainable_original  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "items", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
res = {}
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
model.config.use_cache = False
rows = [json.loads(l) for l in open(a.items)]
SAFE = [r for r in rows if r["split"] in ("train", "dev")]
L = {r["id"]: layout(tok, r) for r in rows}
res["layout"] = {"tokens_max": max(x["n"] for x in L.values()), "tokens_median": float(np.median([x["n"] for x in L.values()])),
                 "line_end_spill_past_line": int(sum(x["spill"] for x in L.values())),
                 "train_tokens_max": max(L[r["id"]]["n"] for r in SAFE)}
print("layout", res["layout"], flush=True)
modA = FSSU("A", model.model.embed_tokens.weight).cuda().float()
modB = FSSU("B", model.model.embed_tokens.weight).cuda().float()
res["params"] = {"A": modA.n_params(), "B": modB.n_params()}
run = Runner(model, modA)
it = next(r for r in SAFE if r["split"] == "train" and r["class"] == "both")
lay = L[it["id"]]

# 1
with torch.no_grad():
    d = []
    for r in SAFE[:6]:
        base = model(input_ids=torch.tensor([L[r["id"]]["ids"]], device="cuda"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        lg, _, _ = run.forward(L[r["id"]], False)
        d.append(float((base - lg).abs().max()))
res["1_base_equivalence"] = {"max_abs_diff": max(d), "PASS": max(d) == 0.0}
print("1", res["1_base_equivalence"], flush=True)

# 2
ok = True
dec_lines = []
for t, e in enumerate(lay["ends"]):
    txt = tok.decode(lay["ids"][e - 3:e + 1]); nxt = tok.decode(lay["ids"][e + 1:e + 2])
    ok &= it["visible"]["lines"][t].endswith(txt.split("\n")[-1]) and nxt.startswith("\n")
    dec_lines.append([txt, nxt])
after = tok.decode(lay["ids"][lay["slot_after"] + 1:lay["slot_after"] + 6])
ok &= after.startswith("\n\nQuestion")
res["2_positions"] = {"PASS": bool(ok), "n_lines": len(lay["ends"]), "line_end_decodes(first3)": dec_lines[:3], "after_slot": after, "slot_position": lay["slot_after"] + 1}
print("2", res["2_positions"], flush=True)

# 3 causality
cap0 = {}
with torch.no_grad():
    lg0, cap0, _ = run.forward(lay, True)
    orig_slot = modA.slot.data.clone()
    modA.slot.data += torch.randn_like(modA.slot) * 0.05
    lg1, cap1, _ = run.forward(lay, True)
    modA.slot.data.copy_(orig_slot)
    lay2 = dict(lay); ids2 = list(lay["ids"]); k = len(ids2) - 5; ids2[k] = ids2[k] + 1; lay2["ids"] = ids2
    lg2, cap2, _ = run.forward(lay2, True)
res["3_causality"] = {"slot_perturbed: local+global unchanged": bool(torch.equal(cap0["l"], cap1["l"]) and torch.equal(cap0["L"], cap1["L"])),
                      "slot_perturbed: answer changed": bool(not torch.equal(lg0, lg1)),
                      "later_token_perturbed: local+global unchanged": bool(torch.equal(cap0["l"], cap2["l"]) and torch.equal(cap0["U"], cap2["U"]))}
res["3_causality"]["PASS"] = all(res["3_causality"].values())
print("3", res["3_causality"], flush=True)

# 4 no label input
bad = copy.deepcopy(it)
bad["truth"] = {k: (np.random.default_rng(0).normal(size=len(v)).tolist() if isinstance(v, list) else 123.0) for k, v in it["truth"].items()}
bad["class"], bad["gold_letter"], bad["cand_labels"], bad["y_und"] = "x", "Z", {}, 9
lb = layout(tok, bad)
with torch.no_grad():
    lg4, cap4, _ = run.forward(lb, True)
res["4_no_label_input"] = {"ids_identical": lb["ids"] == lay["ids"], "outputs_identical": bool(torch.equal(lg4, lg0) and torch.equal(cap4["l"], cap0["l"]))}
res["4_no_label_input"]["PASS"] = all(res["4_no_label_input"].values())
print("4", res["4_no_label_input"], flush=True)

# 5 injection reaches the answer (forced delta scaled to the L16 hidden norm at the slot)
with torch.no_grad():
    hn = float(cap0["slot_hidden_norm"]); g5 = torch.Generator(device="cuda").manual_seed(0); out5 = {}
    for sc in (1.0, 10.0, 100.0):
        v = torch.randn(2560, device="cuda", generator=g5); run.force_delta = v / v.norm() * hn * sc
        lg5, _, _ = run.forward(lay, True)
        out5[f"{sc}x_hidden_norm"] = {"letter_change": float((lg5[LETTER_IDS] - lg0[LETTER_IDS]).abs().max()), "full_logit_change": float((lg5 - lg0).abs().max())}
    run.force_delta = None
    lgoff, _, _ = run.forward(lay, False)
res["5_injection"] = {"slot_hidden_norm_L16": hn, "delta_norm_at_init(zero-init)": float(cap0["delta_norm"]), **out5,
                      "slot_vs_no_slot_letter_diff": float((lg0[LETTER_IDS] - lgoff[LETTER_IDS]).abs().max())}
res["5_injection"]["PASS"] = out5["1.0x_hidden_norm"]["full_logit_change"] > 0   # path reaches the answer; letter sensitivity reported
print("5", res["5_injection"], flush=True)

# 6 module unit tests
u6 = {}
with torch.no_grad():
    for name, m in (("A", modA), ("B", modB)):
        l = torch.tensor([-1.0, -0.5, 0.2], device="cuda"); u = torch.tensor([0.5, 1.0, 1.5], device="cuda")
        Lx, Ux = m.aggregate(l, u)
        perm = torch.tensor([2, 0, 1], device="cuda")
        Lp, Up = m.aggregate(l[perm], u[perm])
        lpad = torch.cat([l, torch.tensor([1.9, -1.9], device="cuda")]); upad = torch.cat([u, torch.tensor([-1.9, 1.9], device="cuda")])
        mask = torch.tensor([True, True, True, False, False], device="cuda")
        Lq, Uq = m.aggregate(lpad, upad, mask)
        L1, U1 = m.aggregate(l[:1], u[:1])
        Le, Ue = m.aggregate(torch.tensor([0.5, -1.0], device="cuda"), torch.tensor([1.0, 0.0], device="cuda"))
        d_e = m.delta(Le, Ue)
        u6[name] = {"permutation_invariant": bool(torch.allclose(Lx, Lp, atol=1e-6) and torch.allclose(Ux, Up, atol=1e-6)),
                    "padding_invariant": bool(torch.allclose(Lx, Lq, atol=1e-6) and torch.allclose(Ux, Uq, atol=1e-6)),
                    "single_point": [float(L1), float(U1)], "empty_set_L_U": [float(Le), float(Ue)], "empty_delta_finite": bool(torch.isfinite(d_e).all())}
    u6["A"]["single_point_exact"] = u6["A"]["single_point"] == [-1.0, 0.5]
    u6["A"]["empty_kept(L>U)"] = u6["A"]["empty_set_L_U"][0] > u6["A"]["empty_set_L_U"][1]
    u6["A"]["intersection_exact"] = [float(x) for x in modA.aggregate(torch.tensor([-1.0, -0.5, 0.2], device="cuda"), torch.tensor([0.5, 1.0, 1.5], device="cuda"))] == [0.20000000298023224, 0.5]
res["6_module"] = u6
res["6_module"]["PASS"] = all(u6[x]["permutation_invariant"] and u6[x]["padding_invariant"] and u6[x]["empty_delta_finite"] for x in "AB") and \
    u6["A"]["single_point_exact"] and u6["A"]["empty_kept(L>U)"] and u6["A"]["intersection_exact"]
print("6", json.dumps(u6), flush=True)

# 7 one step per arm config  +  8 memory / time
orig = trainable_original(model)
run.enable_checkpointing()
frozen = [p for n, p in model.named_parameters() if not p.requires_grad]
from nfw9 import tensor_sha  # noqa: E402
sha0 = tensor_sha(frozen)
longest = max(SAFE, key=lambda r: L[r["id"]]["n"])
r7, r8 = {}, {}
for name, m in (("A", modA), ("B", modB), ("C", None)):
    run.mod = m
    w0 = [p.detach().clone() for _, p in orig]
    masters = [torch.nn.Parameter(p.detach().float().clone()) for _, p in orig]
    opt = torch.optim.AdamW([{"params": masters, "lr": 1e-5}] + ([{"params": list(m.parameters()), "lr": 3e-4}] if m else []), weight_decay=0.01)
    model.train()
    for rep in range(2):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        r = longest
        lg, cap, T = run.forward(L[r["id"]], m is not None)
        loss = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor(["ABC".index(r["gold_letter"])], device="cuda"))
        if m is not None:
            loss = loss + 0.5 * (F.huber_loss(cap["l"], torch.tensor(r["truth"]["l"], device="cuda"), delta=0.1) + F.huber_loss(cap["u"], torch.tensor(r["truth"]["u"], device="cuda"), delta=0.1)) \
                + 0.5 * (F.huber_loss(cap["L"], torch.tensor(r["truth"]["L"], device="cuda"), delta=0.1) + F.huber_loss(cap["U"], torch.tensor(r["truth"]["U"], device="cuda"), delta=0.1))
        loss.backward(); torch.cuda.synchronize()
        if rep == 1:
            r8[name] = {"id": r["id"], "tokens": T, "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "fwd_bwd_sec": round(time.time() - t0, 3)}
        if rep == 0:
            for (n, p), mm in zip(orig, masters):
                mm.grad = p.grad.float(); p.grad = None
            fin = all(torch.isfinite(mm.grad).all() for mm in masters) and (m is None or all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
            gmod = {k: float(p.grad.norm()) for k, p in m.named_parameters() if p.grad is not None} if m else {}
            torch.nn.utils.clip_grad_norm_(masters + (list(m.parameters()) if m else []), 1.0); opt.step()
            with torch.no_grad():
                for (n, p), mm in zip(orig, masters):
                    p.data.copy_(mm.data)
            changed = sum(not torch.equal(p, q) for (_, p), q in zip(orig, w0))
            r7[name] = {"loss": float(loss), "finite": bool(fin), "orig_tensors_changed": f"{changed}/{len(orig)}", "frozen_identical": tensor_sha(frozen) == sha0,
                        "module_grad_norms(first 6)": dict(list(gmod.items())[:6])}
        else:
            for _, p in orig:
                p.grad = None
            if m:
                for p in m.parameters():
                    p.grad = None
    with torch.no_grad():
        for (n, p), q in zip(orig, w0):
            p.data.copy_(q)
    opt.zero_grad(set_to_none=True); del opt, masters
    if m:
        m.load_state_dict(FSSU(name, model.model.embed_tokens.weight).cuda().float().state_dict())
res["7_one_step"] = r7
res["7_one_step"]["PASS"] = all(v["finite"] and v["frozen_identical"] and not v["orig_tensors_changed"].startswith("0/") for v in r7.values())
res["7_one_step"]["kinds"] = sorted({n.split(".")[2] for n, _ in orig})
res["8_memory_time"] = r8
print("7", json.dumps(r7), "\n8", json.dumps(r8), flush=True)
res["ALL_PASS"] = all(res[k]["PASS"] for k in ("1_base_equivalence", "2_positions", "3_causality", "4_no_label_input", "5_injection", "6_module", "7_one_step"))
json.dump(res, open(os.path.join(a.out, "smoke9.json"), "w"), indent=1)
print("SMOKE_DONE ALL_PASS", res["ALL_PASS"], flush=True)
