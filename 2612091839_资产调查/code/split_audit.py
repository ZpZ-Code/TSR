"""Read-only: id collisions e1~train, pairing structure, and which templates each historical training file covers."""
import json, collections, re, glob, os, sys
R = sys.argv[1]
L = lambda f: [json.loads(l) for l in open(f)]
e1 = {i["id"]: i for i in L(f"{R}/e1/items.jsonl")}; tr = {i["id"]: i for i in L(f"{R}/train/items.jsonl")}
com = sorted(set(e1) & set(tr)); print("e1~train same id:", len(com), com[:3])
for k in com[:2]:
    print("  ", k, e1[k]["template"], tr[k]["template"], e1[k]["series_text"] == tr[k]["series_text"], e1[k]["context"][:80] == tr[k]["context"][:80])
for s in ["e3", "e4", "e_new", "real"]:
    it = L(f"{R}/{s}/items.jsonl")
    ctx = collections.Counter(i["context"] for i in it)
    print(s, "distinct contexts:", len(ctx), "of", len(it), "| und items with hidden_truth:", sum(1 for i in it if not i["determinable"] and i.get("hidden_truth")))
tmpl = re.compile(r"\b(T\d+|R_[a-z]+-[a-z]+)")
for f in sorted(glob.glob(f"{R}/*.jsonl")):
    n = 0; c = collections.Counter()
    for l in open(f):
        n += 1
        d = json.loads(l)
        tid = d.get("id") or d.get("template") or (d.get("meta") or {}).get("id") or ""
        m = re.match(r"(T\d+[a-z]?|R_[^_]+|TR3|BENCH|replay)", str(tid))
        c[m.group(1) if m else ("?" if not tid else str(tid)[:8])] += 1
    print(f"{os.path.basename(f):24s} n={n:5d} keys={list(d.keys())[:6]} src={dict(c.most_common(12))}")
