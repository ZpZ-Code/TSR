"""Round 8 smoke tests BEFORE training (train / dev15 items only; the 120 holdout items are never touched here).
python smoke8.py --model M --items config/items_r8.jsonl --out DIR
 1 registers off + original weights untouched == base model (input_ids path), bit-identical full logits
 2 register positions: right after each candidate text's last token and after the options block; decoded neighbourhood
 3 causality: later perturbations (set register, prompt tail) leave earlier L24 states unchanged; earlier ones change later ones
 4 auxiliary heads do not enter the answer: changing head weights leaves the answer logits bit-identical
 5 a forced non-zero register change moves the final answer logits (registers are on the answer path through L25-32)
 6 arm A one optimizer step: finite gradients, unfrozen original weights changed, every frozen weight bit-identical
 7 memory / time: real forward+backward on the longest training unit for A (=C config) and B; eval forward time
 8 two determinable and two undeterminable training items: positions, labels, base answer
 9 layout statistics over ALL items (token counts, candidate-token spill past the option text)
"""
import argparse, json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nfw import LETTER_IDS, NFW, UNFREEZE, Workspace, insert_plan, layout, tensor_sha, trainable_original  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "items", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
res = {}
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
model.config.use_cache = False
rows = [json.loads(l) for l in open(a.items)]
R = {r["id"]: r for r in rows}
SAFE = [r for r in rows if r["role"] in ("train", "train_cf", "dev15")]
assert [tok.encode(x, add_special_tokens=False) for x in (" A", " B", " C")] == [[i] for i in LETTER_IDS]

# 9 layout statistics over all items (tokenisation only)
L = {r["id"]: layout(tok, r["visible"]) for r in rows}
for r in rows:
    assert L[r["id"]]["letters"] == [c["letter"] for c in r["candidates"]]
res["9_layout"] = {"items": len(L), "tokens_max": max(x["n"] for x in L.values()), "tokens_median": float(np.median([x["n"] for x in L.values()])),
                   "train_tokens_max": max(L[r["id"]]["n"] for r in rows if r["role"] in ("train", "train_cf")),
                   "cand_token_spill_past_text": int(sum(s > 0 for x in L.values() for s in x["spill"])),
                   "options_block_token_spill": int(sum(x["opt_spill"] > 0 for x in L.values())),
                   "spill_examples": [[i, x["spill"], x["opt_spill"]] for i, x in L.items() if max(x["spill"] + [x["opt_spill"]]) > 0][:5],
                   "last_option_is_candidate": int(sum(x["opt_end"] == x["cand_end"][1] for x in L.values()))}
print("9", json.dumps(res["9_layout"]), flush=True)

ws = Workspace(model.model.embed_tokens.weight, registers=True, seed=42).cuda().float()
nfw = NFW(model, ws)
res["register_init"] = ws.init_stats
pick = []
for t in ("T7_clock", "T13_excitation"):
    pick.append(next(r["id"] for r in rows if r["role"] == "train" and r["template"] == t and not r["y_und"]))
    pick.append(next(r["id"] for r in rows if r["role"] == "train" and r["template"] == t and r["y_und"]))
pick.append(next(r["id"] for r in rows if r["role"] == "dev15"))
model.eval()

# 1 base equivalence
with torch.no_grad():
    d1 = []
    for i in pick:
        lay = L[i]
        base = model(input_ids=torch.tensor([lay["ids"]], device="cuda"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        lg, *_ = nfw.forward(lay, registers=False)
        d1.append(float((base - lg).abs().max()))
    orig = trainable_original(model, "A")
    d1b = []
    for i in pick:
        base = model(input_ids=torch.tensor([L[i]["ids"]], device="cuda"), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        lg, *_ = nfw.forward(L[i], registers=False)
        d1b.append(float((base - lg).abs().max()))
res["1_base_equivalence"] = {"max_abs_full_logit_diff_registers_off": max(d1), "after_unfreeze_setup_no_update": max(d1b), "PASS": max(d1) == 0 and max(d1b) == 0}
print("1", res["1_base_equivalence"], flush=True)

# 2 positions
p2 = []
with torch.no_grad():
    for i in pick:
        lay = L[i]
        E, read = nfw.embeds(lay, True)
        ins, cpos, spos = insert_plan(lay)
        ok = torch.equal(E[0, cpos[0]], ws.reg_c.to(E.dtype)) and torch.equal(E[0, cpos[1]], ws.reg_c.to(E.dtype)) and torch.equal(E[0, spos], ws.reg_s.to(E.dtype))
        emb = model.model.embed_tokens.weight
        ok &= torch.equal(E[0, cpos[0] - 1], emb[lay["ids"][lay["cand_end"][0]]]) and torch.equal(E[0, cpos[1] - 1], emb[lay["ids"][lay["cand_end"][1]]])
        ok &= E.shape[1] == lay["n"] + 3 and cpos[0] < cpos[1] < spos < E.shape[1] - 1
        tail = tok.decode(lay["ids"][lay["opt_end"] + 1:])
        ok &= "Answer:" in tail and tail.rstrip().endswith("Answer:")
        dec = lambda k: tok.decode(lay["ids"][max(0, k - 6):k + 1])
        p2.append({"id": i, "ok": bool(ok), "cand1_text_end": dec(lay["cand_end"][0]), "cand2_text_end": dec(lay["cand_end"][1]),
                   "options_end": dec(lay["opt_end"]), "next_after_set_register": tok.decode(lay["ids"][lay["opt_end"] + 1:lay["opt_end"] + 4]),
                   "new_positions": {"r_c1": cpos[0], "r_c2": cpos[1], "r_s": spos, "answer_pos": E.shape[1] - 1}})
res["2_positions"] = {"PASS": all(x["ok"] for x in p2), "items": p2}
print("2", res["2_positions"]["PASS"], json.dumps(p2[0]), flush=True)


# 3 causality on L24 states
def states(lay, extra=None):
    nfw.extra = extra
    with torch.no_grad():
        lg, cand, st, read, T = nfw.forward(lay, True)
    nfw.extra = None
    return lg, cand, st


i = pick[0]; lay = L[i]
_, cpos, spos = insert_plan(lay)
lg0, c0, s0 = states(lay)
g = torch.Generator(device="cuda").manual_seed(0)
noise = lambda E: torch.randn(E.shape[-1], device="cuda", generator=g).to(E.dtype) * 0.05


def bump(pos):
    def f(E):
        E = E.clone(); E[0, pos] += noise(E); return E
    return f


lg1, c1, s1 = states(lay, bump(spos))                       # later than both candidate registers
lg2, c2, s2 = states(lay, bump(lay["n"] + 3 - 3))          # prompt tail (after all registers)
lg3, c3, s3 = states(lay, bump(cpos[0]))                    # first candidate register
res["3_causality"] = {"set_register_perturbed: cand logits unchanged": bool(torch.equal(c0, c1)), "set logits changed": bool(not torch.equal(s0, s1)),
                      "tail_perturbed: cand+set logits unchanged": bool(torch.equal(c0, c2) and torch.equal(s0, s2)), "tail: answer changed": bool(not torch.equal(lg0, lg2)),
                      "cand1_register_perturbed: cand2 and set changed": bool(not torch.equal(c0[1], c3[1]) and not torch.equal(s0, s3))}
res["3_causality"]["PASS"] = all(res["3_causality"].values())
print("3", res["3_causality"], flush=True)

# 4 heads do not enter the answer
with torch.no_grad():
    lgA, cA, sA, _, _ = nfw.forward(lay, True)
    sd = {k: v.clone() for k, v in ws.state_dict().items()}
    for m in (ws.cand_head, ws.set_head):
        for p in m.parameters():
            p.add_(torch.randn_like(p))
    lgB, cB, sB, _, _ = nfw.forward(lay, True)
    ws.load_state_dict(sd)
res["4_heads_not_in_answer"] = {"answer_logits_identical": bool(torch.equal(lgA, lgB)), "head_outputs_changed": bool(not torch.equal(cA, cB)),
                                "PASS": bool(torch.equal(lgA, lgB) and not torch.equal(cA, cB))}
print("4", res["4_heads_not_in_answer"], flush=True)

# 5 forced register change moves the answer
with torch.no_grad():
    rc0, rs0 = ws.reg_c.data.clone(), ws.reg_s.data.clone()
    out5 = {}
    for name, scale in (("x1_rms", 1.0), ("x4_rms", 4.0)):
        d = torch.randn(2560, device="cuda", generator=g); d = d / d.pow(2).mean().sqrt() * ws.init_stats["emb_token_rms_median"] * scale
        ws.reg_c.data += d; ws.reg_s.data += d
        lgF, *_ = nfw.forward(lay, True)
        ws.reg_c.data.copy_(rc0); ws.reg_s.data.copy_(rs0)
        out5[name] = {"letter_logit_max_abs_change": float((lgF[LETTER_IDS] - lgA[LETTER_IDS]).abs().max()),
                      "full_logit_max_abs_change": float((lgF - lgA).abs().max())}
    lgN, *_ = nfw.forward(lay, False)
    out5["registers_vs_no_registers_letter_logit_max_abs_diff"] = float((lgN[LETTER_IDS] - lgA[LETTER_IDS]).abs().max())
res["5_forced_register_change"] = out5
res["5_forced_register_change"]["PASS"] = out5["x1_rms"]["letter_logit_max_abs_change"] > 0
print("5", out5, flush=True)

# 6 arm A one optimizer step
nfw.enable_checkpointing()
frozen = [p for n, p in model.named_parameters() if not p.requires_grad]
sha_f0 = tensor_sha(frozen)
w0 = [p.detach().clone() for _, p in orig]
masters = [torch.nn.Parameter(p.detach().float().clone()) for _, p in orig]
opt = torch.optim.AdamW([{"params": masters, "lr": 1e-5}, {"params": list(ws.parameters()), "lr": 3e-4}], weight_decay=0.01)
model.train()
it = R[pick[0]]
lg, cand, st, _, _ = nfw.forward(L[pick[0]], True)
import torch.nn.functional as F  # noqa: E402
loss = F.cross_entropy(lg[LETTER_IDS][None], torch.tensor(["ABC".index(it["gold_letter"])], device="cuda")) + \
    0.5 * F.binary_cross_entropy_with_logits(cand, torch.tensor([float(c["label"]) for c in it["candidates"]], device="cuda")) + \
    0.5 * F.cross_entropy(st[None], torch.tensor([it["state"]], device="cuda"))
loss.backward()
for (n, p), m in zip(orig, masters):
    m.grad = p.grad.float(); p.grad = None
fin = all(torch.isfinite(m.grad).all() for m in masters) and all(torch.isfinite(p.grad).all() for p in ws.parameters())
gnorm_orig = float(torch.norm(torch.stack([m.grad.norm() for m in masters])))
gnorm_new = {k: float(p.grad.norm()) for k, p in ws.named_parameters()}
torch.nn.utils.clip_grad_norm_(masters + list(ws.parameters()), 1.0)
opt.step()
with torch.no_grad():
    for (n, p), m in zip(orig, masters):
        p.data.copy_(m.data)
changed = sum(not torch.equal(p, q) for (_, p), q in zip(orig, w0))
types = sorted({n.split(".")[2] for n, _ in orig})
res["6_arm_A_step"] = {"loss": float(loss), "finite_grads": bool(fin), "grad_norm_original": gnorm_orig, "grad_norm_new": gnorm_new,
                       "unfrozen_tensors_changed": f"{changed}/{len(orig)}", "unfrozen_param_count": sum(p.numel() for _, p in orig),
                       "unfrozen_module_kinds": types, "layer_types": {li: model.config.layer_types[li] for li in UNFREEZE},
                       "frozen_bit_identical": tensor_sha(frozen) == sha_f0, "n_frozen_tensors": len(frozen),
                       "has_GatedDeltaNet": any("linear_attn" in n for n, _ in orig), "has_full_attention": any("self_attn" in n for n, _ in orig),
                       "has_mlp": any(".mlp." in n for n, _ in orig)}
res["6_arm_A_step"]["PASS"] = bool(fin and changed > 0 and res["6_arm_A_step"]["frozen_bit_identical"])
print("6", json.dumps(res["6_arm_A_step"]), flush=True)
opt.zero_grad(set_to_none=True)
del opt
with torch.no_grad():
    for (n, p), q in zip(orig, w0):
        p.data.copy_(q)

# 7 memory / time on the longest training unit
units = {}
for r in rows:
    if r["role"] in ("train", "train_cf"):
        units.setdefault(r["pair_id"], []).append(r["id"])
longest_single = max((u for u in units.values()), key=lambda u: max(L[i]["n"] for i in u))
longest_pair = max((u for u in units.values() if len(u) > 1), key=lambda u: sum(L[i]["n"] for i in u))
m7 = {}
for arm_cfg in ("A", "B"):
    orig_c = trainable_original(model, arm_cfg)
    for name, u in (("longest_item_unit", longest_single), ("longest_pair_unit", longest_pair)):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        for rep in range(2):
            model.train()
            outs = [nfw.forward(L[i], True) for i in u]
            tot = sum(o[0][LETTER_IDS].logsumexp(0) + o[1].sum() + o[2].sum() for o in outs)
            tot.backward()
            for _, p in orig_c:
                p.grad = None
            for p in ws.parameters():
                p.grad = None
            torch.cuda.synchronize()
            if rep == 0:
                t1 = time.time()
        m7[f"{arm_cfg}|{name}"] = {"ids": u, "tokens": [L[i]["n"] + 3 for i in u], "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                   "sec_second_rep": round(time.time() - t1, 3)}
model.eval()
with torch.no_grad():
    ids_e = [r["id"] for r in SAFE[:20]]
    torch.cuda.synchronize(); t0 = time.time()
    for i in ids_e:
        nfw.forward(L[i], True)
    torch.cuda.synchronize()
m7["eval_forward_sec_per_item"] = round((time.time() - t0) / len(ids_e), 3)
mean_tr = float(np.mean([L[r["id"]]["n"] for r in rows if r["role"] in ("train", "train_cf")]))
m7["train_tokens_mean"] = mean_tr
res["7_memory_time"] = m7
print("7", json.dumps(m7), flush=True)

# 8 two determinable + two undeterminable training items
res["8_items"] = []
for i in pick[:4]:
    r = R[i]
    with torch.no_grad():
        lg, *_ = nfw.forward(L[i], False)
    res["8_items"].append({"id": i, "y_und": r["y_und"], "state": r["state_str"], "gold": r["gold_letter"], "cannot": r["cannot_letter"],
                           "candidates": [(c["letter"], c["text"], c["label"]) for c in r["candidates"]],
                           "base_letter_logits": lg[LETTER_IDS].tolist(), "base_pred": "ABC"[int(lg[LETTER_IDS].argmax())],
                           "free_argmax_token": tok.decode([int(lg.argmax())]), "positions": insert_plan(L[i])[1:]})
print("8", json.dumps(res["8_items"]), flush=True)
res["ALL_PASS"] = all(res[k]["PASS"] for k in ("1_base_equivalence", "2_positions", "3_causality", "4_heads_not_in_answer", "5_forced_register_change", "6_arm_A_step"))
json.dump(res, open(os.path.join(a.out, "smoke8.json"), "w"), indent=1, ensure_ascii=False)
print("SMOKE_DONE ALL_PASS", res["ALL_PASS"], flush=True)
