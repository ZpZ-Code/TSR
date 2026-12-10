"""Native short-continuation smoke (20 fixed T15 dev items = the first 20 dev15 ids in sorted order; no generation experiment).
python gen8.py --model M --items config/items_r8.jsonl --ckpt DIR/ckpt_<arm>_ep<k>.pt --arm A|B|C --out FILE [--n_new 8]
Checks that the register prefill works with the model's own KV / recurrent cache: greedy continuation with cache
(prefill inputs_embeds incl. registers, then one token at a time with past_key_values) == greedy continuation recomputed
without cache from the full embedding sequence; also the prefill answer logits == the use_cache=False evaluation path.
"""
import argparse, json, os, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nfw import LETTER_IDS, NFW, Workspace, layout, trainable_original  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "items", "ckpt", "arm", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--n_new", type=int, default=8)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
regs = a.arm in ("A", "B")
ws = Workspace(model.model.embed_tokens.weight, registers=regs, seed=42).cuda().float()
ck = torch.load(a.ckpt)
orig = dict(trainable_original(model, a.arm))
with torch.no_grad():
    for n, v in ck["original_updated"].items():
        orig[n].data.copy_(v.to("cuda"))
    ws.load_state_dict({k: v.cuda() for k, v in ck["workspace"].items()})
nfw = NFW(model, ws)
rows = [json.loads(l) for l in open(a.items)]
ids = sorted(r["id"] for r in rows if r["role"] == "dev15")[:20]
R = {r["id"]: r for r in rows}
emb = model.model.embed_tokens
out = []
with torch.no_grad():
    for i in ids:
        lay = layout(tok, R[i]["visible"])
        lg_eval, *_ = nfw.forward(lay, regs)
        E, _ = nfw.embeds(lay, regs)
        o = model(inputs_embeds=E, use_cache=True)
        pkv, lg = o.past_key_values, o.logits[0, -1].float()
        pre_diff = float((lg - lg_eval).abs().max())
        cached, diffs = [], []
        Efull = E
        for s in range(a.n_new):
            t = int(lg.argmax()); cached.append(t)
            Efull = torch.cat([Efull, emb(torch.tensor([[t]], device="cuda"))], 1)
            ref = model(inputs_embeds=Efull, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            o = model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=pkv, use_cache=True)
            pkv, lg = o.past_key_values, o.logits[0, -1].float()
            diffs.append(float((lg - ref).abs().max()))
            if int(lg.argmax()) != int(ref.argmax()):
                diffs.append("ARGMAX_MISMATCH")
        # no-cache greedy from scratch
        nc, Ef = [], E
        for s in range(a.n_new):
            l2 = model(inputs_embeds=Ef, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            t = int(l2.argmax()); nc.append(t)
            Ef = torch.cat([Ef, emb(torch.tensor([[t]], device="cuda"))], 1)
        out.append({"id": i, "prefill_vs_eval_max_abs": pre_diff, "cached_tokens": cached, "nocache_tokens": nc, "same_tokens": cached == nc,
                    "text": tok.decode(cached), "step_logit_max_abs_diff": diffs})
res = {"arm": a.arm, "ckpt": os.path.basename(a.ckpt), "n": len(out), "same_tokens": sum(x["same_tokens"] for x in out),
       "max_prefill_diff": max(x["prefill_vs_eval_max_abs"] for x in out),
       "max_step_diff": max(d for x in out for d in x["step_logit_max_abs_diff"] if not isinstance(d, str)),
       "argmax_mismatch_steps": sum(d == "ARGMAX_MISMATCH" for x in out for d in x["step_logit_max_abs_diff"]), "items": out}
json.dump(res, open(a.out, "w"), indent=1)
print("GEN_DONE", a.arm, {k: v for k, v in res.items() if k != "items"}, flush=True)
