"""GPU stage 1 (Windows 3060, bf16 frozen base): real-forward smoke tests of the v0.2 injector + cache for the 40 rotated prompts.
python gpu_prep.py --model M --enew .. --e3 .. --items_r4 .. --inter .. --cache4 R4_CACHE_DIR --out DIR
"""
import argparse, copy, hashlib, json, os, sys, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec import ANSWER_PREFIX, LETTER_IDS, make_ctx  # noqa: E402
from cec2 import Injector2, Routed, build, collate, route_matrix, visible_perm  # noqa: E402
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "enew", "e3", "items_r4", "inter", "cache4", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
lock = json.load(open(os.path.join(HERE, "..", "config", "lock.json")))["reused_assets (sha256 checked by code; Windows /home/TSR/diag/2612092127/out/cache)"]
for f in ("cache_train.pt", "cache_dev.pt", "cache_gate.pt", "head.pt"):
    assert shaf(os.path.join(a.cache4, f)) == lock[f], f
assert shaf(a.items_r4) == lock["items_r4.jsonl"] and shaf(a.inter) == lock["intervention_ids.json"]
t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
head = torch.load(os.path.join(a.cache4, "head.pt"))
assert torch.equal(head["W3"].cuda(), model.lm_head.weight[LETTER_IDS].float()) and torch.equal(head["w_norm"].cuda(), model.model.norm.weight.float())
Dp, Dm, rinfo = route_matrix(head["w_norm"], head["W3"])
bank = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l)
        bank[r["id"]] = r
rows = [json.loads(l) for l in open(a.items_r4)]
vis = lambda it: {k: copy.deepcopy(it[k]) for k in ("context", "question", "options", "series_text")}
inj = Injector2(model, None)


def ctx_of(it):
    pr = chat_prompt(tok, it, "full") + ANSWER_PREFIX
    ids_t, ctx = make_ctx(tok, model, it, pr)
    ctx["perm"] = visible_perm(it["options"])
    return ids_t, ctx, pr


def fwd(ids_t, ctx=None):
    inj.ctx, inj.cap = ctx, {}
    with torch.no_grad():
        lg = model(input_ids=ids_t.cuda(), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    inj.ctx = None
    return lg, dict(inj.cap)


class Synth(Routed):
    def __init__(self, Dp, r):
        super().__init__(Dp); self.r = torch.tensor(r)

    def roles(self, b):
        return self.r.to(b["h"].device)[None].expand(b["h"].shape[0], -1).clone(), {}


# ------------------------------------------------------------------ smoke
gate = sorted((r for r in rows if r["role"] == "gate"), key=lambda r: r["id"])
ts = [next(r["id"] for r in gate if r["y_und"] == 0), next(r["id"] for r in gate if r["y_und"] == 1)]
P = {i: ctx_of(vis(bank[i])) for i in ts}
TX = {}
for k, t in enumerate(["What is the capital of France? Answer in one word.", "Write one short sentence about the ocean."]):
    pr = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    TX[f"text{k}"] = tok(pr, return_tensors="pt", add_special_tokens=False).input_ids
inj.remove()
with torch.no_grad():
    ref = {k: model(input_ids=v[0].cuda(), use_cache=False, logits_to_keep=1).logits[0, -1].float() for k, v in P.items()}
    ref.update({k: model(input_ids=v.cuda(), use_cache=False, logits_to_keep=1).logits[0, -1].float() for k, v in TX.items()})
inj = Injector2(model, None)
eq = lambda x, y: bool(torch.equal(x, y))
S = {"route_matrix": rinfo, "items": ts}
S["off_ctx_none_bitwise"] = {k: eq(fwd(v[0])[0], ref[k]) for k, v in P.items()} | {k: eq(fwd(v)[0], ref[k]) for k, v in TX.items()}
capx = {}
for k, v in P.items():
    lg, capx[k] = fwd(v[0], v[1])
    S.setdefault("capture_only_bitwise", {})[k] = eq(lg, ref[k])
inj.module = build("A", Dp).cuda().float().eval()
inj.module.Dp = Dp.cuda()
S["zero_init_bitwise"] = {k: eq(fwd(v[0], v[1])[0], ref[k]) for k, v in P.items()} | {k: eq(fwd(v)[0], ref[k]) for k, v in TX.items()}
g = torch.Generator().manual_seed(43)
with torch.no_grad():
    for mm in (inj.module.rc, inj.module.ru):
        mm[-1].weight.copy_(torch.randn(mm[-1].weight.shape, generator=g) * 0.5); mm[-1].bias.copy_(torch.randn(1, generator=g) * 0.5)
for k, v in P.items():
    lg, cap = fwd(v[0], v[1])
    rec = dict(capx[k], c=v[1]["c"], options=vis(bank[k])["options"])
    with torch.no_grad():
        b = collate([rec], "cuda")
        d, _ = inj.module(b)
        from cec import letter_logits
        cach = letter_logits(b["h"], d, head["w_norm"].cuda(), head["W3"].cuda())[0]
    S.setdefault("nonzero", {})[k] = {"full_vocab_maxabs_change": float((lg - ref[k]).abs().max()), "delta_norm": float(cap["delta"].norm()),
                                      "h_norm": float(cap["h"].norm()), "r_letter": cap["r_letter"].tolist(), "perm": v[1]["perm"],
                                      "letters_ref": ref[k][LETTER_IDS].tolist(), "letters_real": lg[LETTER_IDS].tolist(), "letters_cached": cach.tolist(),
                                      "cached_vs_real_maxabs": float((cach - lg[LETTER_IDS]).abs().max()),
                                      "same_argmax": int(cach.argmax()) == int(lg[LETTER_IDS].argmax())}
S["nonzero_text_bitwise"] = {k: eq(fwd(v)[0], ref[k]) for k, v in TX.items()}
reach = {}
for role, name in enumerate(["cand1", "cand2", "cannot"]):
    r = [0.0, 0.0, 0.0]; r[role] = 10.0
    inj.module = Synth(Dp.cuda(), r).cuda()
    for k, v in P.items():
        lg, cap = fwd(v[0], v[1])
        reach[f"{name}|{k}"] = {"target_letter": "ABC"[v[1]["perm"][role]], "real_argmax_letter": "ABC"[int(lg[LETTER_IDS].argmax())],
                                "full_vocab_argmax_is_target": int(lg.argmax()) == LETTER_IDS[v[1]["perm"][role]], "delta_norm": float(cap["delta"].norm())}
S["synthetic_reachability_real_bf16"] = reach
inj.module = None
inj.remove()
S["removed_bitwise"] = {k: eq(model(input_ids=v[0].cuda(), use_cache=False, logits_to_keep=1).logits[0, -1].float(), ref[k]) for k, v in P.items()}
nz = S["nonzero"]
S["PASS"] = {"off/ctx-none/removed bitwise": all(S["off_ctx_none_bitwise"].values()) and all(S["removed_bitwise"].values()),
             "capture-only bitwise": all(S["capture_only_bitwise"].values()), "zero-init bitwise": all(S["zero_init_bitwise"].values()),
             "text untouched with non-zero module": all(S["nonzero_text_bitwise"].values()),
             "non-zero changes logits": all(x["full_vocab_maxabs_change"] > 0 for x in nz.values()),
             "cached vs real <= 0.25 same argmax": all(x["cached_vs_real_maxabs"] <= 0.25 and x["same_argmax"] for x in nz.values()),
             "synthetic routing reaches mapped letter (real bf16)": all(x["target_letter"] == x["real_argmax_letter"] for x in reach.values())}
json.dump(S, open(os.path.join(a.out, "smoke_v02.json"), "w"), indent=1)
print(json.dumps(S["PASS"], indent=1), flush=True)
if not all(S["PASS"].values()):
    sys.exit("smoke failed -> stop")

# ------------------------------------------------------------------ rotated prompts (cache)
inj = Injector2(model, None)
inter = json.load(open(a.inter))
cache, meta = {}, []
tc = time.time()
for t, ids in inter.items():
    for i in ids:
        it = vis(bank[i])
        txt = [o.split(". ", 1)[1] for o in it["options"]]
        for k in (1, 2):
            rt = copy.deepcopy(it)
            rt["options"] = [f"{'ABC'[j]}. {txt[(j - k) % 3]}" for j in range(3)]
            ids_t, ctx, pr = ctx_of(rt)
            okb = all(tok(pr + " " + L, add_special_tokens=False).input_ids == ids_t[0].tolist() + [li] for L, li in zip("ABC", LETTER_IDS))
            lg, cap = fwd(ids_t, ctx)
            top = torch.topk(lg, 5)
            cache.setdefault(f"rot{k}", {})[i] = {"E": cap["E"].cpu(), "pf": cap["pf"].cpu(), "sid": cap["sid"].cpu(), "q": cap["q"].cpu(),
                                                 "c": ctx["c"].cpu(), "h": cap["h"].cpu(), "real_letter_logits": lg[LETTER_IDS].cpu(),
                                                 "real_argmax": int(lg.argmax()), "real_top5": [[int(x), float(y)] for x, y in zip(top.indices, top.values)],
                                                 "options": rt["options"]}
            meta.append({"rot": k, "id": i, "n_tokens": ctx["n_tokens"], "bpe_ok": okb, "perm": ctx["perm"]})
for k, d in cache.items():
    torch.save(d, os.path.join(a.out, f"cache_{k}.pt"))
json.dump({"meta": meta, "wall_sec": round(time.time() - tc, 1), "total_sec": round(time.time() - t0, 1),
           "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}, open(os.path.join(a.out, "rot_meta.json"), "w"), indent=1)
print("ROT_DONE", {k: len(v) for k, v in cache.items()}, "bpe_ok", sum(m["bpe_ok"] for m in meta), flush=True)
