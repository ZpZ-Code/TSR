"""Post-training real-forward smoke (Windows RTX 3060, bf16 base + float32 trained module injected in the forward).
python post_smoke.py --model M --enew .. --e3 .. --items_r4 .. --train out/train --out out/post
For 6 GATE items (first det + first und of T10/T12/T14 by id) and 2 plain-text prompts:
  * real forward with each trained adapter injected vs the cached float32 computation (predictions.jsonl): |letter logit| <= 0.25, same argmax
  * plain-text prompts: bitwise identical to the unhooked model with every adapter attached (interface not applicable)
  * greedy continuation of 4 tokens (base vs arm A); the module acts only at the answer-prefix position (prefill pass)
"""
import argparse, json, os, sys, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cec import ANSWER_PREFIX, LETTER_IDS, Injector, build, make_ctx  # noqa: E402
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "enew", "e3", "items_r4", "train", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
bank = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l)
        bank[r["id"]] = r
rows = [json.loads(l) for l in open(a.items_r4)]
pred = {}
for l in open(os.path.join(a.train, "predictions.jsonl")):
    r = json.loads(l)
    if r["role"] == "gate":
        pred[(r["arm"], r["id"])] = r
mods = {}
for arm in ("A", "B", "C"):
    ck = torch.load(os.path.join(a.train, f"adapter_{arm}.pt"))
    m = build(arm, ck["H_C"]).cuda().float().eval()
    m.load_state_dict(ck["state_dict"])
    mods[arm] = m
gate = sorted((r for r in rows if r["role"] == "gate"), key=lambda r: r["id"])
sel = []
for t in ("T10_polarity", "T12_increments", "T14_tone"):
    for y in (0, 1):
        sel.append(next(r["id"] for r in gate if r["template"] == t and r["y_und"] == y))
texts = ["What is the capital of France? Answer in one word.", "Write one short sentence about the ocean."]


def run(ids_t, inj=None, ctx=None):
    if inj is not None:
        inj.ctx, inj.cap = ctx, {}
    with torch.no_grad():
        lg = model(input_ids=ids_t.cuda(), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    if inj is not None:
        inj.ctx = None
    return lg


def gen(ids_t, inj=None, ctx=None):
    if inj is not None:
        inj.ctx, inj.cap = ctx, {}
    with torch.no_grad():
        out = model.generate(input_ids=ids_t.cuda(), attention_mask=torch.ones_like(ids_t).cuda(), max_new_tokens=4,
                             do_sample=False, temperature=None, top_p=None, top_k=None)
    if inj is not None:
        inj.ctx = None
    return tok.decode(out[0, ids_t.shape[1]:])


res = {"items": sel, "per_item": {}, "text": {}}
TXT = {}
for k, t in enumerate(texts):
    pr = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    TXT[k] = tok(pr, return_tensors="pt", add_special_tokens=False).input_ids
ref_txt = {k: run(v) for k, v in TXT.items()}
inj = Injector(model, None)
for i in sel:
    it = {k: bank[i][k] for k in ("context", "question", "options", "series_text")}
    pr = chat_prompt(tok, it, "full") + ANSWER_PREFIX
    ids_t, ctx = make_ctx(tok, model, it, pr)
    inj.module = None
    base_real = run(ids_t, inj, ctx)
    r = {"base_real_letters": base_real[LETTER_IDS].tolist(), "base_greedy": gen(ids_t, inj, ctx)}
    for arm, m in mods.items():
        inj.module = m
        lg = run(ids_t, inj, ctx)
        real3 = lg[LETTER_IDS]
        cach3 = torch.tensor(pred[(arm, i)]["letter_logits"], device=real3.device)
        r[arm] = {"real_letters": real3.tolist(), "cached_letters": cach3.tolist(), "maxabs": float((real3 - cach3).abs().max()),
                  "same_argmax": int(real3.argmax()) == int(cach3.argmax()), "delta_norm_real": float(inj.cap["delta"].norm()),
                  "delta_norm_cached": pred[(arm, i)]["delta_norm"], "free_argmax_real": int(lg.argmax()),
                  "free_argmax_cached": pred[(arm, i)]["free_argmax"]}
        if arm == "A":
            r["A"]["p_joint_real"] = inj.cap["p"].tolist()
            r["A"]["p_joint_cached"] = pred[("A", i)]["p_joint"]
            r["A_greedy"] = gen(ids_t, inj, ctx)
    res["per_item"][i] = r
    print(i, json.dumps({k: (v["maxabs"], v["same_argmax"]) for k, v in r.items() if isinstance(v, dict)}), repr(r["base_greedy"]), repr(r.get("A_greedy")), flush=True)
for arm, m in mods.items():
    inj.module = m
    for k, v in TXT.items():
        res["text"][f"{arm}|text{k}"] = bool(torch.equal(run(v, inj, None), ref_txt[k]))
inj.remove()
res["PASS"] = {"cached_vs_real <= 0.25 & same argmax (all arms, all items)":
               all(v["maxabs"] <= 0.25 and v["same_argmax"] for r in res["per_item"].values() for v in r.values() if isinstance(v, dict)),
               "text prompts bitwise untouched": all(res["text"].values())}
res["wall_sec"] = round(time.time() - t0, 1)
res["peak_mem_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
json.dump(res, open(os.path.join(a.out, "smoke_post.json"), "w"), indent=1)
print(json.dumps(res["PASS"]), flush=True)
