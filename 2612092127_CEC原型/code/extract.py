"""GPU stage (Windows RTX 3060, bf16, frozen TimeOmni-1-4B).
smoke : python extract.py --smoke --model M --enew .. --e3 .. --items_r4 .. --out DIR    (pre-training real-forward tests)
run   : python extract.py --model M --enew .. --e3 .. --items_r4 .. --inter .. --out DIR (cache E/q/c/h + base real logits)
One forward per prompt: batch 1, torch.no_grad, use_cache=False, logits_to_keep=1 (only the last position's vocabulary row).
The layer-16 output is pooled inside the hook; no full hidden-state sequence is stored.
"""
import argparse, copy, hashlib, json, os, sys, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec import (ANSWER_PREFIX, LETTER_IDS, LETTERS, CEC, Injector, collate, letter_logits, make_ctx,  # noqa: E402
                 rmsnorm_frozen)
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--enew", required=True)
ap.add_argument("--e3", required=True)
ap.add_argument("--items_r4", required=True)
ap.add_argument("--inter", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
LOCK = {"e_new": "56af414cd7c99dd6773d12c70d0538a885acfc3afee92bdb1a88b54f517957aa",
        "e3": "027ffc7aa2edf56f22d52771038491875e18ddab868cb62dfd9e8d08a08ac75e"}
assert shaf(a.enew) == LOCK["e_new"] and shaf(a.e3) == LOCK["e3"], "item bank hash mismatch"

t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
load_sec = time.time() - t0
W3 = model.lm_head.weight[LETTER_IDS].float()           # [3, 2560]
w_norm = model.model.norm.weight.float()
env = {"torch": torch.__version__, "transformers": __import__("transformers").__version__, "python": sys.version.split()[0],
       "gpu": torch.cuda.get_device_name(0), "model": a.model, "model_class": type(model).__name__, "load_sec": round(load_sec, 1),
       "tied_lm_head": model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
       "norm_eps": getattr(model.model.norm, "eps", None), "letter_tokens": {L: [i, tok.convert_ids_to_tokens(i)] for L, i in zip(LETTERS, LETTER_IDS)},
       "code_sha256": {f: shaf(os.path.join(HERE, f)) for f in ("extract.py", "cec.py", "prompts.py", "eval2.py")},
       "items_r4_sha256": shaf(a.items_r4)}
print(json.dumps(env), flush=True)
torch.save({"w_norm": w_norm.cpu(), "W3": W3.cpu(), "letter_ids": LETTER_IDS}, os.path.join(a.out, "head.pt"))

bank = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l)
        bank[r["id"]] = r
rows = [json.loads(l) for l in open(a.items_r4)]


def visible(it):
    return {k: copy.deepcopy(it[k]) for k in ("context", "question", "options", "series_text")}


def prompt_of(it):
    return chat_prompt(tok, it, "full") + ANSWER_PREFIX


def bpe_check(prompt, ids):
    for L, i in zip(LETTERS, LETTER_IDS):
        ext = tok(prompt + " " + L, add_special_tokens=False).input_ids
        if ext != ids + [i]:
            return False
    return True


def forward(ids_t, inj=None, ctx=None):
    if inj is not None:
        inj.ctx, inj.cap = ctx, {}
    with torch.no_grad():
        out = model(input_ids=ids_t.to("cuda"), use_cache=False, logits_to_keep=1)
    cap = dict(inj.cap) if inj is not None else {}
    if inj is not None:
        inj.ctx = None
    return out.logits[0, -1].float(), cap


def cached_letters(cap, c, module=None):
    """the cached float32 computation used for training/eval"""
    rec = {"E": cap["E"], "pf": cap["pf"], "sid": cap["sid"], "q": cap["q"], "c": c, "h": cap["h"].cpu()}
    b = collate([rec], "cuda")
    with torch.no_grad():
        delta = module(b)[0] if module is not None else torch.zeros_like(b["h"])
        return letter_logits(b["h"], delta, w_norm, W3)[0]


if a.smoke:
    gate = sorted((r for r in rows if r["role"] == "gate"), key=lambda r: r["id"])
    ts = [next(r for r in gate if r["y_und"] == 0), next(r for r in gate if r["y_und"] == 1)]
    texts = ["What is the capital of France? Answer in one word.", "Write one short sentence about the ocean."]
    P = {}
    for r in ts:
        it = visible(bank[r["id"]])
        pr = prompt_of(it)
        ids_t, ctx = make_ctx(tok, model, it, pr)
        P[r["id"]] = (ids_t, ctx, bpe_check(pr, ids_t[0].tolist()))
    for k, t in enumerate(texts):
        pr = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        P[f"text{k}"] = (tok(pr, return_tensors="pt", add_special_tokens=False).input_ids, None, None)
    res = {"env": env, "items": list(P), "checks": {}}
    C = res["checks"]
    ref = {k: forward(v[0])[0] for k, v in P.items()}          # unhooked model
    inj = Injector(model, None)
    eq = lambda x, y: bool(torch.equal(x, y))
    # 1 hooks present, module off / not applicable (ctx=None) -> original path
    C["off_bitwise_equal"] = {k: eq(forward(v[0], inj, None)[0], ref[k]) for k, v in P.items()}
    # 2 extraction path (capture only)
    capx = {}
    for k, v in P.items():
        if v[1] is not None:
            lg, capx[k] = forward(v[0], inj, v[1])
            C.setdefault("capture_only_bitwise_equal", {})[k] = eq(lg, ref[k])
            C.setdefault("bpe_letter_check", {})[k] = v[2]
            C.setdefault("n_tokens/chunks/qtokens", {})[k] = [v[1]["n_tokens"], len(v[1]["chunks"]), len(v[1]["qi"])]
    # 3 zero-initialised module attached
    torch.manual_seed(42)
    mod = CEC().cuda().float().eval()
    inj.module = mod
    for k, v in P.items():
        lg, cap = forward(v[0], inj, v[1])
        C.setdefault("zero_init_bitwise_equal", {})[k] = eq(lg, ref[k])
        if v[1] is not None:
            C.setdefault("zero_init_delta_maxabs", {})[k] = float(cap["delta"].abs().max())
            C.setdefault("E_q_h_identity_maxabs", {})[k] = max(float((cap[n].float() - capx[k][n].float()).abs().max()) for n in ("E", "q", "h"))
    # 4 non-zero delta
    g = torch.Generator(device="cpu").manual_seed(43)
    with torch.no_grad():
        mod.out[-1].weight.copy_(torch.randn(mod.out[-1].weight.shape, generator=g) * 0.02)
        mod.out[-1].bias.copy_(torch.randn(mod.out[-1].bias.shape, generator=g) * 0.02)
    for k, v in P.items():
        lg, cap = forward(v[0], inj, v[1])
        if v[1] is None:
            C.setdefault("nonzero_text_prompt_bitwise_equal", {})[k] = eq(lg, ref[k])
            continue
        real3, ref3 = lg[LETTER_IDS], ref[k][LETTER_IDS]
        cach3 = cached_letters(capx[k], v[1]["c"], mod)
        base_c = cached_letters(capx[k], v[1]["c"], None)
        C.setdefault("nonzero", {})[k] = {
            "delta_norm": float(cap["delta"].norm()), "h_norm": float(cap["h"].norm()),
            "full_vocab_maxabs_change_vs_ref": float((lg - ref[k]).abs().max()),
            "argmax_ref": int(ref[k].argmax()), "argmax_on": int(lg.argmax()),
            "letter_logits_ref": ref3.tolist(), "letter_logits_on_real": real3.tolist(), "letter_logits_on_cached": cach3.tolist(),
            "cached_vs_real_maxabs": float((cach3 - real3).abs().max()), "cached_vs_real_same_argmax": int(cach3.argmax()) == int(real3.argmax()),
            "base_cached_vs_real_maxabs": float((base_c - ref3).abs().max()), "base_same_argmax": int(base_c.argmax()) == int(ref3.argmax()),
            "p_joint": cap["p"].tolist()}
    # 5 hooks removed
    inj.remove()
    C["removed_bitwise_equal"] = {k: eq(forward(v[0])[0], ref[k]) for k, v in P.items()}
    # 6 frozen norm check against the backbone's last_hidden_state
    for k, v in P.items():
        if v[1] is None:
            continue
        with torch.no_grad():
            lh = model.model(input_ids=v[0].to("cuda"), use_cache=False).last_hidden_state[0, -1].float()
        mine = rmsnorm_frozen(capx[k]["h"].cuda(), w_norm)
        C.setdefault("norm_check", {})[k] = {"cos": float(torch.nn.functional.cosine_similarity(lh, mine, dim=0)),
                                             "maxabs": float((lh - mine).abs().max())}
    nz = C["nonzero"]
    res["PASS"] = {
        "off/not-applicable bitwise": all(C["off_bitwise_equal"].values()) and all(C["removed_bitwise_equal"].values()),
        "capture-only bitwise": all(C["capture_only_bitwise_equal"].values()),
        "zero-init bitwise": all(C["zero_init_bitwise_equal"].values()),
        "text prompts untouched with non-zero module": all(C["nonzero_text_prompt_bitwise_equal"].values()),
        "non-zero delta changes logits": all(x["full_vocab_maxabs_change_vs_ref"] > 0 for x in nz.values()),
        "cached vs real <= 0.25 and same argmax": all(x["cached_vs_real_maxabs"] <= 0.25 and x["cached_vs_real_same_argmax"] for x in nz.values()),
        "E/q/h identity": all(x == 0 for x in C["E_q_h_identity_maxabs"].values()),
        "norm check cos >= 0.9999": all(x["cos"] >= 0.9999 for x in C["norm_check"].values()),
        "bpe letter check": all(C["bpe_letter_check"].values())}
    res["peak_mem_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["wall_sec"] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(a.out, "smoke_pre.json"), "w"), indent=1)
    print(json.dumps(res["PASS"], indent=1), flush=True)
    sys.exit(0)

# ------------------------------------------------------------------ cache extraction
inter = json.load(open(a.inter)) if a.inter else {}
jobs = [(r["role"], r["id"], visible(bank[r["id"]])) for r in rows]
for t, ids in inter.items():
    for i in ids:
        it = visible(bank[i])
        sw = copy.deepcopy(it)  # swap the two substantive option texts, letters stay in place
        from prompts import CANNOT
        pos = [k for k, o in enumerate(sw["options"]) if o.split(". ", 1)[1] != CANNOT]
        L0, T0 = sw["options"][pos[0]].split(". ", 1)
        L1, T1 = sw["options"][pos[1]].split(". ", 1)
        sw["options"][pos[0]], sw["options"][pos[1]] = f"{L0}. {T1}", f"{L1}. {T0}"
        jobs.append(("swap", i, sw))
        mk = copy.deepcopy(it)
        mk["series_text"] = {k: ", ".join(["NaN"] * len(v.split(","))) for k, v in mk["series_text"].items()}
        jobs.append(("mask", i, mk))
inj = Injector(model, None)
cache = {}
meta = open(os.path.join(a.out, "extract_meta.jsonl"), "w")
meta.write(json.dumps({"env": env}) + "\n")
fails = []
tc = time.time()
for n, (role, i, it) in enumerate(jobs):
    try:
        pr = prompt_of(it)
        ids_t, ctx = make_ctx(tok, model, it, pr)
        ok = bpe_check(pr, ids_t[0].tolist())
        t1 = time.time()
        lg, cap = forward(ids_t, inj, ctx)
        torch.cuda.synchronize()
        dt = time.time() - t1
    except torch.cuda.OutOfMemoryError:
        fails.append({"role": role, "id": i, "error": "OOM"}); torch.cuda.empty_cache(); continue
    except Exception as e:  # recorded, never substituted
        fails.append({"role": role, "id": i, "error": repr(e)[:300]}); continue
    top = torch.topk(lg, 5)
    cache.setdefault(role, {})[i] = {
        "E": cap["E"].cpu(), "pf": cap["pf"].cpu(), "sid": cap["sid"].cpu(), "q": cap["q"].cpu(), "c": ctx["c"].cpu(),
        "h": cap["h"].cpu(), "real_letter_logits": lg[LETTER_IDS].cpu(), "real_argmax": int(lg.argmax()),
        "real_top5": [[int(x), float(y)] for x, y in zip(top.indices, top.values)],
        "options": it["options"]}
    meta.write(json.dumps({"role": role, "id": i, "n_tokens": ctx["n_tokens"], "n_chunks": len(ctx["chunks"]),
                           "n_value_tokens": [sum(len(c[1]) for c in ctx["chunks"] if c[0] == s) for s in range(4)],
                           "n_q_tokens": len(ctx["qi"]), "bpe_letter_ok": ok, "prompt_sha256": hashlib.sha256(pr.encode()).hexdigest(),
                           "E_maxabs": float(cap["E"].abs().max()), "h_norm": float(cap["h"].norm()), "sec": round(dt, 3)}) + "\n")
    if n % 50 == 0:
        print(f"{n}/{len(jobs)} {role} {i} n_tok={ctx['n_tokens']} chunks={len(ctx['chunks'])} {dt:.2f}s", flush=True)
for role, d in cache.items():
    torch.save(d, os.path.join(a.out, f"cache_{role}.pt"))
meta.write(json.dumps({"summary": True, "done": {k: len(v) for k, v in cache.items()}, "failed": fails,
                       "wall_sec": round(time.time() - tc, 1), "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}) + "\n")
meta.close()
print("ALL_DONE", {k: len(v) for k, v in cache.items()}, "failed", len(fails), f"wall {time.time() - tc:.0f}s", flush=True)
