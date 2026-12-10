"""Post-hoc diagnostic (CPU): change of the centred 3 letter logits (arm - base) grouped by the position of the
'Cannot be determined' option. If the module could route abstention to the right letter, the shift would be largest at
the cannot letter in every group; a group-independent shift means a fixed letter-position bias.
python letter_shift.py -> ../evidence/analysis/letter_shift.json"""
import collections, json, os
H = os.path.dirname(os.path.abspath(__file__))
rows = {(json.loads(l)["role"], json.loads(l)["id"]): json.loads(l) for l in open(f"{H}/../config/items_r4.jsonl")}
P = {}
for l in open(f"{H}/../evidence/train/predictions.jsonl"):
    r = json.loads(l); P[(r["arm"], r["role"], r["id"])] = r
out = {}
for arm in "ABC":
    for role in ("train", "dev", "gate"):
        acc = collections.defaultdict(list)
        for (a, ro, i), p in P.items():
            if a != arm or ro != role:
                continue
            d = [x - y for x, y in zip(p["letter_logits"], P[("base", ro, i)]["letter_logits"])]
            acc[rows[(ro, i)]["cannot_letter"]].append([x - sum(d) / 3 for x in d])
        out[f"{arm}|{role}"] = {f"cannot_at_{k}": {"mean_centred_shift_A_B_C": [sum(v[j] for v in vs) / len(vs) for j in range(3)], "n": len(vs)}
                                for k, vs in sorted(acc.items())}
json.dump(out, open(f"{H}/../evidence/analysis/letter_shift.json", "w"), indent=1)
for k, v in out.items():
    print(k, {g: [round(x, 3) for x in s["mean_centred_shift_A_B_C"]] + [s["n"]] for g, s in v.items()})
