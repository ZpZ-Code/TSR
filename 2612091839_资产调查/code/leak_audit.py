"""Read-only: (1) do det / und items share a context (twin structure)?  (2) does any test item's serialized series
appear verbatim inside a historical training file's prompts (train/test leakage)?"""
import json, collections, glob, os, sys
R = sys.argv[1]
L = lambda f: [json.loads(l) for l in open(f)]
tests = {s: L(f"{R}/{s}/items.jsonl") for s in ["e1", "e_new", "e3", "e4", "real"]}
for s, it in tests.items():
    g = collections.defaultdict(list)
    for i in it: g[(i["template"], i["context"])].append(i["determinable"])
    mixed = sum(1 for v in g.values() if len(set(v)) == 2)
    print(f"{s}: context groups={len(g)} size>1={sum(len(v)>1 for v in g.values())} mixed det/und groups={mixed}")
keys = {}
for s, it in tests.items():
    for i in it:
        st = next(iter(i["series_text"].values()))
        if len(st) > 80: keys[st[:80]] = (s, i["id"])
for f in sorted(glob.glob(f"{R}/*.jsonl")):
    hit = collections.Counter()
    for l in open(f):
        d = json.loads(l)
        txt = " ".join(m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content")) for m in d.get("messages", []) if m.get("role") == "user")
        if not txt: txt = json.dumps(d.get("series_text", ""))
        for k, v in keys.items():
            if k in txt: hit[v[0]] += 1
    print(f"{os.path.basename(f):22s} leaked-test-series hits: {dict(hit) or 0}")
