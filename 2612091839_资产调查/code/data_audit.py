"""Read-only audit of the historical item sets (no regeneration).
python data_audit.py --root <det2/data dir> --sets e1,e_new,e3,e4,real,train [--tok <tokenizer dir>] --out audit.json
For every set: item count, fields, per-template counts (determinable / non-determinable), gold-letter balance,
option counts, insufficiency types, series count and length, serialized-text length (chars, and tokens if --tok),
image presence, and cross-set overlap of ids and of exact series content (leakage check).
"""
import argparse, collections, hashlib, json, os, statistics as st


def load(root, s):
    fn = os.path.join(root, s, "items.jsonl")
    return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else None


def series_hash(it):
    return hashlib.md5(json.dumps(it.get("series_text") or it.get("series"), sort_keys=True).encode()).hexdigest()


def q(xs):
    xs = sorted(xs)
    return {"min": xs[0], "med": xs[len(xs) // 2], "max": xs[-1], "mean": round(st.mean(xs), 1)} if xs else None


def text_of(it):
    return "\n".join(f"{k}: {v}" for k, v in (it.get("series_text") or {}).items())


ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--sets", default="e1,e_new,e3,e4,real,train")
ap.add_argument("--tok", default="")
ap.add_argument("--out", default="audit.json")
a = ap.parse_args()
tok = None
if a.tok:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)

rep, hashes, idsets = {}, {}, {}
for s in a.sets.split(","):
    items = load(a.root, s)
    if items is None:
        rep[s] = "MISSING"
        continue
    r = {"n": len(items), "fields": sorted(set().union(*[set(i) for i in items]))}
    by = collections.defaultdict(lambda: [0, 0])
    for i in items:
        by[i["template"]][0 if i.get("determinable") else 1] += 1
    r["templates"] = {k: {"det": v[0], "und": v[1]} for k, v in sorted(by.items())}
    r["determinable_frac"] = round(sum(bool(i.get("determinable")) for i in items) / len(items), 3)
    r["gold_label"] = dict(collections.Counter(i.get("gold_label") for i in items).most_common())
    r["gold_letter"] = dict(collections.Counter(i.get("gold_letter") for i in items).most_common())
    r["und_letter"] = dict(collections.Counter((i.get("letter_of") or {}).get("und") for i in items).most_common())
    r["n_options"] = dict(collections.Counter(len(i.get("options", [])) for i in items))
    r["insufficiency"] = dict(collections.Counter(i.get("insufficiency") for i in items).most_common())
    r["n_series"] = dict(collections.Counter(len(i.get("series_text") or i.get("series") or {}) for i in items))
    r["series_len"] = q([len(v) for i in items for v in (i.get("series") or {}).values() if isinstance(v, list)])
    r["prompt_chars"] = q([len(i.get("context", "")) + len(i.get("question", "")) + len(text_of(i)) for i in items])
    if tok:
        r["series_tokens"] = q([len(tok(text_of(i)).input_ids) for i in items])
    r["has_image"] = sum(bool(i.get("image")) for i in items)
    r["has_checks"] = sum(bool(i.get("checks")) for i in items)
    r["has_hidden_truth"] = sum("hidden_truth" in i for i in items)
    r["example_id"] = items[0]["id"]
    rep[s] = r
    hashes[s] = {series_hash(i) for i in items}
    idsets[s] = {i["id"] for i in items}

ov = {}
ks = list(hashes)
for x in range(len(ks)):
    for y in range(x + 1, len(ks)):
        a_, b_ = ks[x], ks[y]
        ov[f"{a_}~{b_}"] = {"same_id": len(idsets[a_] & idsets[b_]), "same_series": len(hashes[a_] & hashes[b_])}
rep["_overlap"] = ov
json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
for s, r in rep.items():
    if s.startswith("_") or r == "MISSING":
        print(s, r if r == "MISSING" else "")
        continue
    print(f"== {s}: n={r['n']} det_frac={r['determinable_frac']} opts={r['n_options']} series_len={r['series_len']} "
          f"tokens={r.get('series_tokens')} img={r['has_image']} checks={r['has_checks']}")
    print("   templates:", {k: f"{v['det']}/{v['und']}" for k, v in r["templates"].items()})
    print("   insufficiency:", r["insufficiency"])
    print("   gold_letter:", r["gold_letter"], " und_letter:", r["und_letter"])
print("overlap:", {k: v for k, v in ov.items() if v["same_id"] or v["same_series"]})
