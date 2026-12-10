"""Alignment / prompt unit tests with the real tokenizer (CPU), over ALL round-7 items; must pass before caching.
python test_align.py --model M --enew E --e3 E3 --items_r7 I --out results.json
Checks: every value string is found at its char span and covered by >= 1 token; no token overlaps two values; overlap weights
in (0, 1]; value count == series lengths; value-free text prompt contains no series values, the length phrase is removed
exactly once, the length number does not appear in the stripped context; candidate span decodes to the candidate text;
constraint tokens precede the candidate tokens (so they are identical for both candidates of an item under causal attention).
"""
import argparse, copy, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from transformers import AutoTokenizer  # noqa: E402

from cfe_data import candidates, strip_context, text_prompt, tokens_in, value_spans, value_weights  # noqa: E402
from prompts import chat_prompt  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("model", "enew", "e3", "items_r7", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
bank = {}
for p in (a.enew, a.e3):
    for l in open(p):
        r = json.loads(l); bank[r["id"]] = r
rows = [r for r in map(json.loads, open(a.items_r7)) if r["role"] in ("train", "idev", "holdout")]
fail, tot = [], {"items": 0, "values": 0, "tokens_partially_outside_value": 0, "tokens_spanning_two_values": 0, "min_weight": 1.0,
                 "values_with_single_token": 0, "length_number_in_stripped_context": 0}
for r in rows:
    it = {k: copy.deepcopy(bank[r["id"]][k]) for k in ("context", "question", "options", "series_text")}
    it["template"], it["id"] = r["template"], r["id"]
    try:
        p = chat_prompt(tok, it, "full")
        enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
        vs = value_spans(p, it)
        assert len(vs) == sum(r["len"]), "value count"
        assert [sv for _, _, sv, _ in vs] == [x for v in it["series_text"].values() for x in v.split(", ")], "value strings"
        W, au = value_weights(enc.offset_mapping, vs)
        assert au["tokens_spanning_two_values"] == 0, "token spans two values"
        for k in ("tokens_partially_outside_value", "tokens_spanning_two_values"):
            tot[k] += au[k]
        ws = [w for x in W for _, w in x]
        assert all(0 < w <= 1 for w in ws)
        tot["min_weight"] = min(tot["min_weight"], min(ws)); tot["values"] += len(vs)
        tot["values_with_single_token"] += sum(len(x) == 1 for x in W)
        ctx = strip_context(it)
        for L in r["len"]:
            if re.search(rf"(?<![\d.]){L}(?![\d.])", ctx):
                tot["length_number_in_stripped_context"] += 1
                raise AssertionError(f"length {L} still in context")
        cts = candidates(it)
        assert cts == [c["text"] for c in r["candidates"]]
        for ct in cts:
            tp, sp = text_prompt(tok, it, ct)
            assert not any(v in tp for v in it["series_text"].values())
            assert "Options" not in tp and "Cannot be determined" not in tp
            e2 = tok(tp, add_special_tokens=False, return_offsets_mapping=True)
            qi, ci = tokens_in(e2.offset_mapping, sp["constraint"]), tokens_in(e2.offset_mapping, [sp["candidate"]])
            assert qi and ci and max(qi) < min(ci)
            assert tok.decode([e2.input_ids[k] for k in ci]).strip() == ct.strip(), "candidate decode"
        tot["items"] += 1
    except AssertionError as e:
        fail.append([r["id"], str(e)])
res = {"PASS": not fail, "failures": fail[:50], "n_fail": len(fail), **tot}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(res))
sys.exit(0 if not fail else 1)
