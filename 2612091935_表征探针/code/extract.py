"""Step 2 (GPU, Windows RTX 3060, bf16): frozen last-token features, no generation, no 'Answer:' suffix.
  primary   L32 = backbone.last_hidden_state[:, -1]           (== hidden_states[32], after final RMSNorm)
  auxiliary L16 = output of decoder layer index 15 at [:, -1]   (== hidden_states[16]); one hook, stores only the last row
Calls the text backbone (model.model) directly, so no vocabulary logits are computed.

smoke : python extract.py --smoke --model M --items e3.jsonl --ids T10_polarity_0000,T10_polarity_0080 --ref round1.pt --out DIR
        -> for each id: reference full forward with output_hidden_states=True vs the new path (2 forwards / id)
run   : python extract.py --model M --name NAME --enew e_new.jsonl --e3 e3.jsonl --sample sample_list.jsonl --out DIR
        -> both input conditions (full, text_only) for every sampled item; writes feats_<NAME>_<cond>.npz + meta_<NAME>.jsonl
"""
import argparse, hashlib, json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", default="")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--items", default="")
ap.add_argument("--ids", default="")
ap.add_argument("--ref", default="")
ap.add_argument("--enew", default="")
ap.add_argument("--e3", default="")
ap.add_argument("--sample", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
sha = lambda b: hashlib.sha256(b).hexdigest()

t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
for p in model.parameters():
    p.requires_grad_(False)
backbone = model.model
load_sec = time.time() - t0
cap = {}
hook = backbone.layers[15].register_forward_hook(
    lambda m, i, o: cap.__setitem__("l16", (o[0] if isinstance(o, tuple) else o)[:, -1, :].float().cpu()))


def encode(item, cond):
    prompt = chat_prompt(tok, item, cond)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    # last valid token: batch 1, no padding, no truncation -> position -1; record it
    last_id = int(ids[0, -1])
    return prompt, ids, last_id


def feats(ids):
    cap.clear()
    with torch.inference_mode():
        out = backbone(input_ids=ids.to("cuda"), use_cache=False)
    return cap["l16"][0].numpy(), out.last_hidden_state[0, -1].float().cpu().numpy()


env = {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
       "python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0), "model": a.model,
       "backbone_class": type(backbone).__name__, "load_sec": round(load_sec, 1),
       "tokenizer_json_sha256": sha(open(os.path.join(a.model, "tokenizer.json"), "rb").read()),
       "chat_template_sha256": sha(open(os.path.join(a.model, "chat_template.jinja"), "rb").read()),
       "extract_py_sha256": sha(open(__file__, "rb").read()),
       "prompts_py_sha256": sha(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.py"), "rb").read()),
       "eval2_py_sha256": sha(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval2.py"), "rb").read())}

if a.smoke:
    rows = {json.loads(l)["id"]: json.loads(l) for l in open(a.items)}
    ref = torch.load(a.ref) if a.ref else {}
    res = {"env": env, "checks": []}
    for i in a.ids.split(","):
        prompt, ids, last_id = encode(rows[i], "full")
        with torch.inference_mode():
            full = backbone(input_ids=ids.to("cuda"), use_cache=False, output_hidden_states=True)
        h16_ref = full.hidden_states[16][0, -1].float().cpu()
        h32_ref = full.hidden_states[32][0, -1].float().cpu()
        l16, l32 = feats(ids)
        l16, l32 = torch.from_numpy(l16), torch.from_numpy(l32)
        cos = lambda x, y: float(torch.nn.functional.cosine_similarity(x, y, dim=0))
        r = {"id": i, "n_tokens": ids.shape[1], "n_hidden_states": len(full.hidden_states),
             "last_token_id": last_id, "last_token_str": tok.decode([last_id]), "prompt_tail": prompt[-60:],
             "dim": [l16.numel(), l32.numel()],
             "L16_maxabs_vs_fullforward": float((l16 - h16_ref).abs().max()), "L16_cos": cos(l16, h16_ref),
             "L32_maxabs_vs_fullforward": float((l32 - h32_ref).abs().max()), "L32_cos": cos(l32, h32_ref),
             "L32_equals_lasthidden_vs_hs32": bool(torch.equal(full.last_hidden_state[0, -1].float().cpu(), h32_ref))}
        if i in ref:  # round-1 stored read-out (fp16, computed with an 'Answer:' suffix appended -> causal prefix identical)
            r["L16_cos_vs_round1"] = cos(l16, ref[i]["last"][16].float())
            r["L32_cos_vs_round1"] = cos(l32, ref[i]["last"][32].float())
        res["checks"].append(r)
        print(json.dumps(r), flush=True)
    res["peak_mem_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    json.dump(res, open(os.path.join(a.out, f"smoke_{a.name or os.path.basename(a.model)}.json"), "w"), indent=1)
    sys.exit(0)

items = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l)
        items[r["id"]] = r
sample = [json.loads(l) for l in open(a.sample)]
env["sample_sha256"] = sha(open(a.sample, "rb").read())
env["enew_sha256"] = sha(open(a.enew, "rb").read())
env["e3_sha256"] = sha(open(a.e3, "rb").read())
meta = open(os.path.join(a.out, f"meta_{a.name}.jsonl"), "w")
meta.write(json.dumps({"env": env}) + "\n")
for cond in ("full", "text_only"):
    ids_done, L16, L32, fails = [], [], [], []
    tc = time.time()
    for k, s in enumerate(sample):
        it = items[s["id"]]
        assert sha(json.dumps(it["series_text"], sort_keys=True, ensure_ascii=False).encode()) == s["series_sha256"]
        try:
            prompt, ids, last_id = encode(it, cond)
            t1 = time.time()
            l16, l32 = feats(ids)
            torch.cuda.synchronize()
            dt = time.time() - t1
        except torch.cuda.OutOfMemoryError as e:
            fails.append({"id": s["id"], "error": "OOM"}); torch.cuda.empty_cache(); continue
        except Exception as e:  # keep the record, never substitute
            fails.append({"id": s["id"], "error": repr(e)[:300]}); continue
        ids_done.append(s["id"]); L16.append(l16); L32.append(l32)
        meta.write(json.dumps({"cond": cond, "id": s["id"], "n_tokens": int(ids.shape[1]), "last_token_id": last_id,
                               "prompt_sha256": sha(prompt.encode()), "token_ids_sha256": sha(ids.numpy().tobytes()),
                               "sec": round(dt, 3)}) + "\n")
        if k % 40 == 0:
            print(f"{a.name} {cond} {k}/{len(sample)} n_tok={ids.shape[1]} {dt:.2f}s", flush=True)
    np.savez(os.path.join(a.out, f"feats_{a.name}_{cond}.npz"), ids=np.array(ids_done), L16=np.stack(L16).astype(np.float32),
             L32=np.stack(L32).astype(np.float32))
    meta.write(json.dumps({"cond": cond, "summary": True, "done": len(ids_done), "failed": fails,
                           "wall_sec": round(time.time() - tc, 1),
                           "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}) + "\n")
    meta.flush()
    print(f"{a.name} {cond} done {len(ids_done)} failed {len(fails)} wall {time.time() - tc:.0f}s", flush=True)
hook.remove()
meta.close()
print("ALL_DONE", a.name, flush=True)
