"""Minimal run test: load a Qwen3.5-family checkpoint (Qwen3.5-4B / TimeOmni-1-4B) with plain transformers, run a
handful of items, and extract frozen hidden states.  No training, no architecture change.

python hidden_probe.py --model /data/TSR/models/TimeOmni-1-4B --name timeomni4b \
    --items /data/TSR/det2/data/e3/items.jsonl:2,/data/TSR/det2/data/real/items.jsonl:2 \
    --device cpu --dtype float32 --gen_tokens 48 --out probe_timeomni4b

What it records (written to <out>.json and <out>.pt):
  * loader class actually used, missing / unexpected keys, whether the vision tower was loaded
  * module tree of the text stack (embed_tokens -> 32 decoder layers [linear_attention x3, full_attention] x8 -> norm -> lm_head)
  * for every item: token count, char->token span of the serialized series, shapes of all hidden_states
  * hidden-state read-outs per layer (L+1 = 33 tensors incl. the embedding output):
      last  = residual stream at the generation position (last prompt token)
      ser   = mean over the tokens of the serialized-series block
      ans   = residual stream at the token right after the forced assistant prefix "Answer:" (direct-answer read-out)
  * next-token probabilities of " A" / " B" / " C" after "Answer:" (the model's direct answer, no reasoning)
  * a forward-hook check that hidden_states[i+1] equals the output of model.layers[i]
  * a short greedy generation to confirm the model decodes normally
The prompt is exactly det2/code/eval2.py build_messages(variant="base", modality="text"); thinking is switched off.
--timeomni_sys adds the official TimeOmni system prompt (<think>/<answer> format).
"""
import argparse, json, os, sys, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.environ.get("DET2_CODE", "/data/TSR/det2/code"))
from eval2 import build_messages  # noqa: E402  (same prompt as all historical runs)

TIMEOMNI_SYS = ("Output Format:\n<think>Your step-by-step reasoning process that justifies your answer</think>\n"
                "<answer>Your final answer(Note: Only output a single uppercase letter of the correct option)</answer>")

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--items", required=True, help="path:k[,path:k] -> first k determinable + first k non-determinable of the first template")
ap.add_argument("--device", default="cpu")
ap.add_argument("--dtype", default="float32")
ap.add_argument("--gen_tokens", type=int, default=48)
ap.add_argument("--timeomni_sys", type=int, default=0)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(a.threads)
dt = getattr(torch, a.dtype)
log = {"model": a.model, "name": a.name, "device": a.device, "dtype": a.dtype, "torch": torch.__version__}

# ---------- load ----------
t0 = time.time()
tok = AutoTokenizer.from_pretrained(a.model)
model, info = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, output_loading_info=True)
model.to(a.device).eval()
log["load_sec"] = round(time.time() - t0, 1)
log["loader_class"] = type(model).__name__
log["missing_keys"] = len(info["missing_keys"]); log["unexpected_keys"] = len(info["unexpected_keys"])
log["unexpected_key_examples"] = sorted(info["unexpected_keys"])[:5]
log["has_visual"] = any("visual" in n for n, _ in model.named_modules())
log["n_params_B"] = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
base = model.model  # text stack
cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
log["text_config"] = {k: getattr(cfg, k, None) for k in ["hidden_size", "num_hidden_layers", "num_attention_heads",
                      "num_key_value_heads", "head_dim", "intermediate_size", "vocab_size", "full_attention_interval",
                      "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
                      "linear_conv_kernel_dim", "tie_word_embeddings"]}
log["layer_types"] = list(getattr(cfg, "layer_types", []))
log["module_tree"] = {
    "embed_tokens": str(base.embed_tokens),
    "layer0": str(base.layers[0])[:1500],
    "layer3": str(base.layers[3])[:1500],
    "norm": str(base.norm),
    "lm_head": str(model.lm_head),
}

# ---------- items ----------
items = []
for spec in a.items.split(","):
    path, k = spec.rsplit(":", 1)
    rows = [json.loads(l) for l in open(path)]
    t = rows[0]["template"]
    rows = [r for r in rows if r["template"] == t]
    items += [r for r in rows if r["determinable"]][: int(k)] + [r for r in rows if not r["determinable"]][: int(k)]

letters = {L: tok(" " + L, add_special_tokens=False).input_ids for L in "ABC"}
letters_nospace = {L: tok(L, add_special_tokens=False).input_ids for L in "ABC"}
log["letter_token_ids"] = {"with_space": letters, "no_space": letters_nospace}

# hook: capture output of every decoder layer to verify hidden_states indexing
cap = {}
hooks = [layer.register_forward_hook(lambda m, i, o, j=j: cap.__setitem__(j, (o[0] if isinstance(o, tuple) else o).detach()))
         for j, layer in enumerate(base.layers)]

res_log, saved = [], {}
for it in items:
    msgs = build_messages(it, "text", "", "base")
    if a.timeomni_sys:
        msgs = [{"role": "system", "content": TIMEOMNI_SYS}] + msgs
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = prompt + "Answer:"
    enc = tok(full, return_offsets_mapping=True, return_tensors="pt")
    ids = enc.input_ids.to(a.device)
    offs = enc.offset_mapping[0].tolist()
    n_prompt = len(tok(prompt).input_ids)
    c0 = full.index("Data (comma-separated"); c1 = full.index("\n\nQuestion:")
    ser = [i for i, (s, e) in enumerate(offs) if s >= c0 and e <= c1 and e > s]
    cap.clear()
    t1 = time.time()
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    fwd = time.time() - t1
    hs = out.hidden_states  # tuple(L+1) of [1, T, H]
    hook_ok = all(torch.allclose(cap[j].float(), hs[j + 1].float(), atol=1e-3, rtol=1e-3) for j in range(len(base.layers) - 1))
    last_ok = torch.allclose(base.norm(cap[len(base.layers) - 1]).float(), hs[-1].float(), atol=1e-3, rtol=1e-3)
    H = torch.stack([h[0] for h in hs])  # [L+1, T, H]
    rd = {"last": H[:, n_prompt - 1].half().cpu(), "ser": H[:, ser].mean(1).half().cpu(), "ans": H[:, -1].half().cpu()}
    logits = out.logits[0, -1].float()
    p = torch.softmax(logits, -1)
    pl = {L: round(p[letters[L][0]].item() + p[letters_nospace[L][0]].item(), 4) for L in "ABC"}
    # short greedy generation from the plain prompt (no forced prefix)
    t2 = time.time()
    gen_ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
    with torch.no_grad():
        g = model.generate(gen_ids, max_new_tokens=a.gen_tokens, do_sample=False)
    gen_txt = tok.decode(g[0, gen_ids.shape[1]:], skip_special_tokens=False)
    rec = {"id": it["id"], "determinable": it["determinable"], "gold_letter": it["gold_letter"],
           "und_letter": it["letter_of"]["und"], "n_tokens": ids.shape[1], "n_prompt_tokens": n_prompt,
           "series_token_span": [ser[0], ser[-1]] if ser else None, "n_series_tokens": len(ser),
           "n_hidden_states": len(hs), "hidden_shape": list(hs[0].shape), "logits_shape": list(out.logits.shape),
           "hook_matches_hidden_states": bool(hook_ok), "final_norm_matches_last": bool(last_ok),
           "p_letter_after_Answer": pl, "argmax_letter": max(pl, key=pl.get),
           "forward_sec": round(fwd, 2), "gen_sec": round(time.time() - t2, 2), "gen_text": gen_txt,
           "prompt_tail": prompt[-160:]}
    res_log.append(rec)
    saved[it["id"]] = rd
    print(json.dumps({k: v for k, v in rec.items() if k not in ("prompt_tail",)}, ensure_ascii=False), flush=True)
for h in hooks:
    h.remove()
log["items"] = res_log
log["readout_shapes"] = {k: list(v.shape) for k, v in next(iter(saved.values())).items()}
if a.device.startswith("cuda"):
    log["peak_mem_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
json.dump(log, open(a.out + ".json", "w"), indent=1, ensure_ascii=False)
torch.save(saved, a.out + ".pt")
print("saved", a.out + ".json", a.out + ".pt", "readouts", log["readout_shapes"])
