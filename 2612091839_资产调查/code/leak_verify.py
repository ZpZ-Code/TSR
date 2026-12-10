"""Follow-up to leak_audit: for prefix hits, test whether the FULL serialized series of the test item appears."""
import json, sys
R = sys.argv[1]
L = lambda f: [json.loads(l) for l in open(f)]
tests = [(s, i) for s in ["e4", "real"] for i in L(f"{R}/{s}/items.jsonl")]
pref = {}
for s, i in tests:
    st = next(iter(i["series_text"].values()))
    if len(st) > 80: pref.setdefault(st[:80], []).append((s, i["id"], st))
f = f"{R}/wt7_full.jsonl"
full_hits, prefix_only, ex = 0, 0, []
for l in open(f):
    d = json.loads(l)
    txt = " ".join(m["content"] for m in d["messages"] if m["role"] == "user" and isinstance(m["content"], str))
    for k, lst in pref.items():
        if k in txt:
            for s, iid, st in lst:
                if st in txt: full_hits += 1; ex.append(("FULL", s, iid, d["id"]))
                else: prefix_only += 1; ex.append(("PREFIX", s, iid, d["id"], k[:60]))
print("wt7_full: full-series hits", full_hits, "prefix-only hits", prefix_only)
for e in ex[:8]: print(e)
