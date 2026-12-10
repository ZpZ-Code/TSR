"""Round 7 one-off L16 cache (GPU, frozen TimeOmni-1-4B bf16, forward stopped after layers[15]).
python cache7.py --model M --enew E --e3 E3 --items_r7 config/items_r7.jsonl --lock config/lock.json --out DIR
Writes DIR/cache_r7.pt: per item value memory (overlap-weighted L16 mean per original value string, fp16) + visible value
features + series ids; per candidate the L16 states of the constraint tokens (context incl. series names + question) and of the
candidate tokens of its own value-free text prompt (fp16). Plus DIR/cache_audit.json (alignment / prompt audits, timing, memory).
Hashes of the item banks, items_r7 and the code files are checked against lock.json before anything runs.
"""
import argparse, copy, hashlib, json, os, re, sys, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cfe_data import candidates, strip_context, text_prompt, tokens_in, value_features, value_spans, value_weights  # noqa: E402
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "enew", "e3", "items_r7", "lock", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
lock = json.load(open(a.lock))
for name, p in (("e_new", a.enew), ("e3", a.e3), ("items_r7", a.items_r7)):
    assert shaf(p) == lock["hashes"][name], f"hash mismatch {name}"
for f in ("cfe_data.py", "prompts.py", "eval2.py", "cache7.py"):
    assert shaf(os.path.join(HERE, f)) == lock["code_hashes"][f], f"code hash mismatch {f}"
print("hash checks ok", flush=True)

bank = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l); bank[r["id"]] = r
rows = [json.loads(l) for l in open(a.items_r7)]
rows = [r for r in rows if r["role"] in ("train", "idev", "holdout")]
if a.limit:
    rows = rows[:a.limit]
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
L16 = 15


class Stop(Exception):
    pass


cap = {}


def hook(m, i, o):
    cap["h"] = (o[0] if isinstance(o, tuple) else o)[0]
    raise Stop


model.model.layers[L16].register_forward_hook(hook)


def l16(ids):
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
    except Stop:
        pass
    return cap.pop("h")


V, VF, VS, voff = [], [], [], [0]
QT, qoff, CT, coff = [], [0], [], [0]
audit = {"tokens_partially_outside_value": 0, "tokens_spanning_two_values": 0, "values": 0, "nan_values": 0,
         "max_values": 0, "max_constraint_tokens": 0, "max_candidate_tokens": 0, "max_full_tokens": 0, "length_number_in_text_prompt": []}
examples, t0 = [], time.time()
torch.cuda.reset_peak_memory_stats()
for n, r in enumerate(rows):
    it = {k: copy.deepcopy(bank[r["id"]][k]) for k in ("context", "question", "options", "series_text")}
    it["template"], it["id"] = r["template"], r["id"]
    # ---- full prompt -> value memory
    prompt = chat_prompt(tok, it, "full")
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    vs = value_spans(prompt, it)
    W, au = value_weights(enc.offset_mapping, vs)
    for k in ("tokens_partially_outside_value", "tokens_spanning_two_values"):
        audit[k] += au[k]
    feats, sids = value_features(it)
    assert len(feats) == len(vs)
    H = l16(enc.input_ids).float()
    rep = torch.stack([sum(w * H[k] for k, w in ws) / sum(w for _, w in ws) for ws in W])
    V.append(rep.half().cpu()); VF.append(torch.from_numpy(feats)); VS.append(torch.from_numpy(sids))
    voff.append(voff[-1] + len(vs))
    audit["values"] += len(vs); audit["nan_values"] += sum(sv == "NaN" for _, _, sv, _ in vs)
    audit["max_values"] = max(audit["max_values"], len(vs)); audit["max_full_tokens"] = max(audit["max_full_tokens"], len(enc.input_ids))
    # ---- value-free text prompt, one per candidate (display order)
    cts = candidates(it)
    assert cts == [c["text"] for c in r["candidates"]], r["id"]
    ctx = strip_context(it)
    for L in r["len"]:
        if re.search(rf"(?<![\d.]){L}(?![\d.])", ctx):
            audit["length_number_in_text_prompt"].append([r["id"], L])
    for ct in cts:
        tp, sp = text_prompt(tok, it, ct)
        assert not any(v in tp for v in it["series_text"].values())
        e2 = tok(tp, add_special_tokens=False, return_offsets_mapping=True)
        qi, ci = tokens_in(e2.offset_mapping, sp["constraint"]), tokens_in(e2.offset_mapping, [sp["candidate"]])
        H2 = l16(e2.input_ids)
        QT.append(H2[qi].half().cpu()); CT.append(H2[ci].half().cpu())
        qoff.append(qoff[-1] + len(qi)); coff.append(coff[-1] + len(ci))
        audit["max_constraint_tokens"] = max(audit["max_constraint_tokens"], len(qi)); audit["max_candidate_tokens"] = max(audit["max_candidate_tokens"], len(ci))
        if n < 3:
            examples.append({"id": r["id"], "text_prompt": tp, "constraint_tokens": len(qi), "candidate_tokens": [tok.decode([e2.input_ids[k]]) for k in ci]})
    if n % 100 == 0:
        print(n, r["id"], f"{time.time() - t0:.0f}s", flush=True)
cache = {"version": "r7-cache-1", "ids": [r["id"] for r in rows], "V": torch.cat(V), "VF": torch.cat(VF), "VS": torch.cat(VS),
         "voff": torch.tensor(voff), "QT": torch.cat(QT), "qoff": torch.tensor(qoff), "CT": torch.cat(CT), "coff": torch.tensor(coff),
         "layer": "model.layers[15] output (L16)", "model": a.model}
torch.save(cache, os.path.join(a.out, "cache_r7.pt"))
audit.update(n_items=len(rows), sec=round(time.time() - t0, 1), peak_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
             cache_sha256=shaf(os.path.join(a.out, "cache_r7.pt")), cache_bytes=os.path.getsize(os.path.join(a.out, "cache_r7.pt")), examples=examples)
json.dump(audit, open(os.path.join(a.out, "cache_audit.json"), "w"), indent=1)
print("CACHE_DONE", json.dumps({k: v for k, v in audit.items() if k != "examples"}), flush=True)
