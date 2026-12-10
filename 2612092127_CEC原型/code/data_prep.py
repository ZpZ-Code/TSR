"""Step 0 (CPU, read-only on the item banks): dev sampling, candidate 0/1 labels + audit, verifier re-run, input-field audit.
python data_prep.py      (paths fixed below; BasicTS env: numpy + scipy)
Writes ../config/items_r4.jsonl (one row per used item: role, candidates in display order, labels, joint state, letters),
../config/intervention_ids.json, ../evidence/data/{data_prep.txt, label_audit.json, verifier_rerun.jsonl, field_audit.json}.
"""
import collections, hashlib, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/datasets/zpz/warehouse/TSC"
sys.path.insert(0, HERE)
sys.path.insert(1, f"{ROOT}/det2/code")
from prompts import CANNOT, user_message  # noqa: E402  (frozen round-2 copy)
from gen_items import plausible  # noqa: E402  (generator's own chi2 criterion, read-only import)
from gen_items2 import T6_SIG, T9_DMAX, T9_SIG, T9_STEP, t6_rss, t7_onset  # noqa: E402
from gen_items3 import Q, T10_ALLOW  # noqa: E402

ENEW, E3 = f"{ROOT}/det2/data/e_new/items.jsonl", f"{ROOT}/det2/data/e3/items.jsonl"
SAMPLE = f"{ROOT}/诊断/2612091935_表征探针/config/sample_list.jsonl"
TRAIN_T = ["T6_alias", "T7_clock", "T9_common_driver"]
GATE = ["T10_polarity", "T11_wrap", "T12_increments", "T14_tone"]
lock = json.load(open(f"{HERE}/../config/lock.json"))
EV = f"{HERE}/../evidence/data"
os.makedirs(EV, exist_ok=True)
log = []
P = lambda *s: (print(*s), log.append(" ".join(map(str, s))))
shaf = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
sha = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

for k, p in (("e_new/items.jsonl", ENEW), ("e3/items.jsonl", E3), ("sample_list.jsonl", SAMPLE)):
    h = shaf(p)
    assert h == lock["data"]["hashes_checked_by_code"][k], f"{k} hash {h} != locked"
    P(f"hash ok {k} {h[:12]}")

items = {}
for p in (ENEW, E3):
    for l in open(p):
        r = json.loads(l)
        items[r["id"]] = r
sample = [json.loads(l) for l in open(SAMPLE)]


def validate(it):  # identical to round 2 data_prep.validate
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


# ------------------------------------------------------------------ dev sampling
train = [s for s in sample if s["role"] == "train"]
gate = [s for s in sample if s["role"] == "diag" and s["template"] in GATE]
assert len(train) == 240 and len(gate) == 160
tr_ids = {s["id"] for s in train}
tr_ctx = {s["context_sha256"] for s in train}
tr_ser = {s["series_sha256"] for s in train}
r2_ids = {s["id"] for s in sample}
rng = np.random.default_rng(42)
dev, dev_pool_log = [], {}
for t in TRAIN_T:
    for det in (True, False):
        pool = [r for r in items.values() if r["template"] == t and bool(r["determinable"]) == det and r["id"] not in r2_ids]
        inv = [r["id"] for r in pool if validate(r)]
        ok = [r for r in pool if not validate(r)]
        ov_ctx = [r["id"] for r in ok if sha(r["context"]) in tr_ctx]
        ov_ser = [r["id"] for r in ok if sha(r["series_text"]) in tr_ser]
        cand = sorted(r["id"] for r in ok if sha(r["context"]) not in tr_ctx and sha(r["series_text"]) not in tr_ser)
        dev_pool_log[f"{t}|det={det}"] = {"unsampled": len(pool), "invalid": inv, "context_overlap_with_train": len(ov_ctx),
                                          "series_overlap_with_train": len(ov_ser), "eligible": len(cand)}
        if len(cand) < 10:
            P(f"INSUFFICIENT dev {t} det={det}: {len(cand)} eligible < 10 -> taking all {len(cand)}, not substituting")
            pick = cand
        else:
            pick = list(rng.choice(cand, 10, replace=False))
        for i in sorted(pick):
            r = items[i]
            dev.append({"id": i, "role": "dev", "template": t, "y_und": int(not det),
                        "series_sha256": sha(r["series_text"]), "context_sha256": sha(r["context"])})
P("dev pool:", json.dumps(dev_pool_log))
P("dev sample:", dict(collections.Counter((s["template"], s["y_und"]) for s in dev)))
# dev must not overlap train/gate by id / context / series
for name, other in (("train", train), ("gate", gate)):
    P(f"dev vs {name} overlap: id {len({s['id'] for s in dev} & {s['id'] for s in other})} "
      f"context {len({s['context_sha256'] for s in dev} & {s['context_sha256'] for s in other})} "
      f"series {len({s['series_sha256'] for s in dev} & {s['series_sha256'] for s in other})}")
for s in train:
    s["role"] = "train"
for s in gate:
    s["role"] = "gate"
used = train + dev + gate


# ------------------------------------------------------------------ candidate labels + audit
def candidates(it):
    """returns (cands, problems). cands = list of dicts in display order (input-visible text only + label for supervision)."""
    probs = []
    opt = [(o.split(". ", 1)[0], o.split(". ", 1)[1]) for o in it["options"]]
    cannot = [L for L, txt in opt if txt == CANNOT]
    if len(cannot) != 1:
        probs.append(f"n_cannot_options={len(cannot)}")
    subs = [(L, txt) for L, txt in opt if txt != CANNOT]
    if len(subs) != 2 or subs[0][1] == subs[1][1]:
        probs.append("substantive options not 2 distinct")
    inv = {}
    for k, v in it["answer_opts"].items():
        inv.setdefault(v, []).append(k)
    hyps = [c["hyp"] for c in it["checks"]]
    if len(set(hyps)) != len(hyps) or set(hyps) != set(it["answer_opts"]):
        probs.append(f"checks hyps {hyps} vs answer_opts {sorted(it['answer_opts'])}")
    cons = {c["hyp"]: bool(c["consistent"]) for c in it["checks"]}
    out = []
    for L, txt in subs:
        ks = inv.get(txt, [])
        if len(ks) != 1:
            probs.append(f"option {L} text matches {len(ks)} answer_opts")
            continue
        if it["letter_of"].get(ks[0]) != L:
            probs.append(f"letter_of[{ks[0]}]={it['letter_of'].get(ks[0])} != {L}")
        out.append({"letter": L, "text": txt, "hyp": ks[0], "consistent": int(cons.get(ks[0], -1))})
    n = sum(c["consistent"] == 1 for c in out)
    if n == 0:
        probs.append("BLOCK: 00 (no consistent candidate)")
    if n not in (1, 2):
        probs.append(f"n_consistent={n}")
    if bool(it["determinable"]) != (n == 1):
        probs.append("determinable != (n_consistent==1)")
    if it["determinable"] and n == 1 and it["gold_label"] != [c["hyp"] for c in out if c["consistent"]][0]:
        probs.append("gold_label != consistent hyp")
    if not it["determinable"] and it["gold_label"] != "und":
        probs.append("und gold_label")
    if it["letter_of"].get(it["gold_label"]) != it["gold_letter"]:
        probs.append("gold_letter mismatch")
    if cannot and not it["determinable"] and it["gold_letter"] != cannot[0]:
        probs.append("und gold_letter is not the cannot option")
    return out, cannot[0] if cannot else None, probs


rows, label_probs = [], {}
for s in used:
    it = items[s["id"]]
    cands, cannot_letter, probs = candidates(it)
    if probs:
        label_probs[s["id"]] = probs
    state = ["00", "10", "01", "11"].index(f"{cands[0]['consistent']}{cands[1]['consistent']}") if len(cands) == 2 else -1
    rows.append({**s, "candidates": [{"letter": c["letter"], "text": c["text"], "consistent": c["consistent"]} for c in cands],
                 "cannot_letter": cannot_letter, "gold_letter": it["gold_letter"], "joint_state": state,
                 "n_series": len(it["series_text"])})
P("label audit problems:", len(label_probs), json.dumps(label_probs)[:2000])
js = collections.defaultdict(collections.Counter)
for x in rows:
    js[f"{x['role']}|{x['template']}"][["00", "10", "01", "11"][x["joint_state"]]] += 1
P("joint states by role/template:", json.dumps({k: dict(v) for k, v in js.items()}))
P("max n_series:", max(r["n_series"] for r in rows))


# ------------------------------------------------------------------ verifier re-run on serialized values
def ser(it, k=None):
    st = it["series_text"]
    k = k or list(st)[0]
    return np.array([np.nan if t.strip() == "NaN" else float(t) for t in st[k].split(",")], dtype=np.float64)


num = lambda pat, s: float(re.search(pat, s).group(1))


def verify(it):
    t, c, qn = it["template"], it["context"], it["question"]
    hyps = {x["hyp"] for x in it["checks"]}
    if t == "T6_alias":
        y = ser(it)
        L = len(y)
        out = {}
        for k, txt in it["answer_opts"].items():
            f = float(txt.split(" Hz")[0])
            out[k] = bool(plausible(t6_rss(y, f), L, 3, T6_SIG))
        return out
    if t == "T7_clock":
        D = int(num(r"offset of at most (\d+) samples", c))
        a, b = ser(it, "sensor_A"), ser(it, "sensor_B")
        da = t7_onset(b) - t7_onset(a)
        return {"b_after": bool(da > -D), "a_after": bool(da < D)}
    if t == "T9_common_driver":
        x, y = ser(it, "X"), ser(it, "Y")
        L = len(y)
        pl_direct = any(plausible(float(((y[k:] - x[:-k]) ** 2).sum()), L - k, 0, np.sqrt(2) * T9_SIG) for k in range(1, T9_DMAX + 1))
        pl_common = float(np.abs(np.diff(y)).max()) <= T9_STEP + 6 * T9_SIG
        return {"direct": bool(pl_direct), "common": bool(pl_common)}
    if t == "T10_polarity":
        y = ser(it)
        dy = np.diff(y)
        net = float(np.mean(y[-5:]) - np.mean(y[:5]))
        ok = {pp: bool(np.max(pp * dy) <= T10_ALLOW) for pp in (1, -1)}
        return {"higher": ok[int(np.sign(net))], "lower": ok[-int(np.sign(net))]}
    if t == "T11_wrap":
        R = int(num(r"more than (\d+) parts per hour", c))
        K = int(num(r"compared with (\d+)", qn))
        obs = ser(it).astype(np.int64)
        d = np.diff(obs) % 1000
        extra = (R - d) // 1000
        tmin, tmax = int(d.sum()), int(d.sum() + 1000 * extra.sum())
        return {"more": tmax > K, "notmore": tmin <= K}
    if t == "T12_increments":
        m = re.search(r"between ([\d.]+) m and ([\d.]+) m", c)
        a, b = float(m.group(1)), float(m.group(2))
        thr = num(r"exceed ([\d.]+) m", qn)
        dlt = ser(it)
        Mx = float(max(0.0, np.cumsum(dlt).max()))
        return {"yes": (b + Mx) > thr, "no": (a + Mx) <= thr}
    if t == "T14_tone":
        y = ser(it)
        L = len(y)
        f = num(r"tone at exactly ([\d.]+) cycles", c)
        amin = num(r"amplitude at least ([\d.]+) \(", c)
        smax = num(r"it is at most ([\d.]+)\.", c)
        tt = np.arange(L)
        A = np.vstack([np.ones(L), np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        if float(np.hypot(coef[1], coef[2])) >= amin:
            r_pres = float(((A @ coef - y) ** 2).sum())
        else:
            ph = np.arctan2(coef[2], coef[1])
            w = amin * np.sin(2 * np.pi * f * tt + ph)
            r_pres = float((((y - w) - (y - w).mean()) ** 2).sum())
        r_abs = float(((y - y.mean()) ** 2).sum())
        return {"present": bool(plausible(r_pres, L, 3, smax, Q)), "absent": bool(plausible(r_abs, L, 1, smax, Q))}
    raise ValueError(t)


ver_rows, disagree = [], collections.Counter()
per_t = collections.Counter()
for s in used:
    it = items[s["id"]]
    try:
        v = verify(it)
        field = {x["hyp"]: bool(x["consistent"]) for x in it["checks"]}
        dis = sorted(k for k in field if v.get(k) != field[k])
        rec = {"id": s["id"], "role": s["role"], "template": s["template"], "y_und": s["y_und"], "rerun": v, "field": field, "disagree": dis}
    except Exception as e:
        rec = {"id": s["id"], "role": s["role"], "template": s["template"], "error": repr(e)}
        dis = ["error"]
    ver_rows.append(rec)
    per_t[(s["template"], s["role"])] += 1
    if dis:
        disagree[(s["template"], s["role"])] += 1
P("verifier re-run (serialized values) disagreements per template/role:",
  {f"{t}|{r}": f"{disagree[(t, r)]}/{n}" for (t, r), n in sorted(per_t.items())})
# the required '2 per template incl. both classes' spot check = first det + first und item by id of each template
spot = []
for t in TRAIN_T + GATE:
    for yu in (0, 1):
        r = sorted((x for x in ver_rows if x["template"] == t and x["y_und"] == yu), key=lambda x: x["id"])[0]
        spot.append({"id": r["id"], "y_und": yu, "rerun": r.get("rerun"), "field": r.get("field"), "agree": not r.get("disagree") and "error" not in r})
P("spot check (first det + first und per template):", json.dumps([(x["id"], x["agree"]) for x in spot]))
block = [f"{t}|{r}" for (t, r), n in per_t.items() if disagree[(t, r)] / n > 0.10]
if block:
    P("BLOCKING: systematic disagreement in", block)

# ------------------------------------------------------------------ input field audit
forbidden_text_hits = collections.Counter()
for s in used:
    it = items[s["id"]]
    msg = user_message(it, "full")[0]["content"]
    for c in it["checks"]:
        if c["why"] and c["why"] in msg:
            forbidden_text_hits["checks.why"] += 1
    for w in (it["gold_label"], it.get("hidden_truth")):
        if w and w not in ("und",) and re.search(rf"\b{re.escape(w)}\b", msg) and w not in ("yes", "no", "more", "higher", "lower", "present", "absent", "direct", "common"):
            forbidden_text_hits[f"label token '{w}'"] += 1
field_audit = {"fields read by prompts.user_message": ["context", "question", "options", "series_text", "extra (none present)"],
               "fields read for candidates (model input)": ["options (visible text; 'X. ' prefix stripped)"],
               "fields read ONLY for labels/targets": ["checks[].hyp/consistent", "answer_opts (text->hyp map)", "letter_of", "gold_letter", "gold_label", "determinable"],
               "forbidden text found in prompts": dict(forbidden_text_hits),
               "note": "hyp key words such as 'higher'/'yes' can occur naturally in option/question text; they are not leaked labels"}
P("field audit:", json.dumps(field_audit))

# ------------------------------------------------------------------ intervention ids (GATE, 5 per template)
rng_i = np.random.default_rng(42)
inter = {t: sorted(rng_i.choice(sorted(s["id"] for s in gate if s["template"] == t), 5, replace=False).tolist()) for t in GATE}
P("intervention ids:", inter)

os.makedirs(f"{HERE}/../config", exist_ok=True)
with open(f"{HERE}/../config/items_r4.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(inter, open(f"{HERE}/../config/intervention_ids.json", "w"), indent=1)
json.dump({"label_problems": label_probs, "spot_check": spot, "blocking": block}, open(f"{EV}/label_audit.json", "w"), indent=1)
with open(f"{EV}/verifier_rerun.jsonl", "w") as f:
    for r in ver_rows:
        f.write(json.dumps(r) + "\n")
json.dump(field_audit, open(f"{EV}/field_audit.json", "w"), indent=1)
json.dump(dev_pool_log, open(f"{EV}/dev_pool.json", "w"), indent=1)
open(f"{EV}/data_prep.txt", "w").write("\n".join(log) + "\n")
P("items_r4 sha256", shaf(f"{HERE}/../config/items_r4.jsonl"))
