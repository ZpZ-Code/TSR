"""Step 1 (CPU, read-only on data): validate candidate pools, cross-boundary duplicate check, seed-42 sampling.
python data_prep.py --enew <e_new/items.jsonl> --e3 <e3/items.jsonl> --out <config dir> --ev <evidence dir>
Writes config/sample_list.jsonl (locked), evidence/exclusions.json, evidence/data_prep.txt.
Rules: see config/lock.json.
"""
import argparse, collections, hashlib, json, os

import numpy as np

TRAIN_T = ["T6_alias", "T7_clock", "T9_common_driver"]
DIAG_T = ["T10_polarity", "T11_wrap", "T12_increments", "T13_excitation", "T14_tone", "T15_coincide"]
N_TRAIN, N_DIAG = 40, 20
REQ = ["id", "template", "determinable", "gold_label", "gold_letter", "letter_of", "options", "checks",
       "series_text", "context", "question"]
CANNOT = "Cannot be determined from the given data"


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate(it):
    miss = [k for k in REQ if k not in it or it[k] in (None, "", [], {})]
    if miss:
        return "missing:" + ",".join(miss)
    cons = [c["hyp"] for c in it["checks"] if c.get("consistent")]
    if len(cons) == 0:
        return "zero_witness"
    if bool(it["determinable"]) != (len(cons) == 1):
        return f"det_vs_checks(n_consistent={len(cons)})"
    if it["determinable"] and it["gold_label"] != cons[0]:
        return "gold_label!=consistent_hyp"
    if not it["determinable"] and it["gold_label"] != "und":
        return "und_gold_label"
    if it["letter_of"].get(it["gold_label"]) != it["gold_letter"]:
        return "letter_of_mismatch"
    opt = {o.split(". ", 1)[0]: o.split(". ", 1)[1] for o in it["options"]}
    want = CANNOT if it["gold_label"] == "und" else (it.get("answer_opts") or {}).get(it["gold_label"])
    if opt.get(it["gold_letter"]) != want:
        return "option_text_mismatch"
    if set(it["letter_of"].values()) != set(opt):
        return "letter_set_mismatch"
    return None


ap = argparse.ArgumentParser()
ap.add_argument("--enew", required=True)
ap.add_argument("--e3", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ev", required=True)
a = ap.parse_args()
log = []
P = lambda *s: (print(*s), log.append(" ".join(map(str, s))))

pools = {}
for path, tmpls, role in ((a.enew, TRAIN_T, "train"), (a.e3, DIAG_T, "diag")):
    rows = [json.loads(l) for l in open(path)]
    pools[role] = [r for r in rows if r.get("template") in tmpls]
    P(f"{role}: file {path} sha256={hashlib.sha256(open(path, 'rb').read()).hexdigest()} "
      f"rows={len(rows)} pool={len(pools[role])}")

excl = {"invalid": [], "cross_boundary": []}
valid = {}
for role, rows in pools.items():
    v = []
    for r in rows:
        why = validate(r)
        if why:
            excl["invalid"].append({"id": r.get("id"), "role": role, "reason": why})
        else:
            v.append(r)
    valid[role] = v
    P(f"{role}: valid {len(v)} / {len(rows)}; reasons {collections.Counter(e['reason'] for e in excl['invalid'] if e['role'] == role)}")

tr_ids = {r["id"] for r in pools["train"]}
tr_ser = {sha(r["series_text"]) for r in pools["train"]}
tr_ctx = {r["context"] for r in pools["train"]}
keep = []
for r in valid["diag"]:
    hits = [n for n, c in (("id", r["id"] in tr_ids), ("series", sha(r["series_text"]) in tr_ser),
                           ("context", r["context"] in tr_ctx)) if c]
    if hits:
        excl["cross_boundary"].append({"id": r["id"], "hits": hits})
    else:
        keep.append(r)
valid["diag"] = keep
P(f"cross-boundary duplicates removed from diag pool: {len(excl['cross_boundary'])}")
# within-diag exact series duplicates (reported, not removed)
cs = collections.Counter(sha(r["series_text"]) for r in valid["diag"])
P(f"within-diag-pool exact series duplicates: {sum(c - 1 for c in cs.values() if c > 1)}")

rng = np.random.default_rng(42)
sample = []
for role, tmpls, n in (("train", TRAIN_T, N_TRAIN), ("diag", DIAG_T, N_DIAG)):
    for t in tmpls:
        for det in (True, False):
            cand = sorted(r["id"] for r in valid[role] if r["template"] == t and bool(r["determinable"]) == det)
            if len(cand) < n:
                P(f"INSUFFICIENT {role} {t} det={det}: {len(cand)} < {n} (taking all, not substituting)")
                pick = cand
            else:
                pick = list(rng.choice(cand, n, replace=False))
            by = {r["id"]: r for r in valid[role]}
            for i in sorted(pick):
                r = by[i]
                sample.append({"id": i, "role": role, "template": t, "y_und": int(not det),
                               "series_sha256": sha(r["series_text"]), "context_sha256": sha(r["context"])})
P(f"sample: {collections.Counter((s['role'], s['template'], s['y_und']) for s in sample)}")

# context groups within the diag sample (bootstrap clusters) and any id/series/context overlap inside the sample
d = [s for s in sample if s["role"] == "diag"]
t = [s for s in sample if s["role"] == "train"]
P("sample cross-boundary overlap: ids", len({s['id'] for s in d} & {s['id'] for s in t}),
  "series", len({s['series_sha256'] for s in d} & {s['series_sha256'] for s in t}),
  "context", len({s['context_sha256'] for s in d} & {s['context_sha256'] for s in t}))
g = collections.Counter((s["template"], s["context_sha256"]) for s in d)
P(f"diag sample context groups: {len(g)} groups for {len(d)} items; groups with >1 item: {sum(c > 1 for c in g.values())}")

os.makedirs(a.out, exist_ok=True); os.makedirs(a.ev, exist_ok=True)
with open(os.path.join(a.out, "sample_list.jsonl"), "w") as f:
    for s in sample:
        f.write(json.dumps(s) + "\n")
json.dump(excl, open(os.path.join(a.ev, "exclusions.json"), "w"), indent=1)
P("sample_list sha256", hashlib.sha256(open(os.path.join(a.out, "sample_list.jsonl"), "rb").read()).hexdigest())
open(os.path.join(a.ev, "data_prep.txt"), "w").write("\n".join(log) + "\n")
