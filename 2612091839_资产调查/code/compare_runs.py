"""Cross-check two hidden_probe.py runs of the same model (e.g. A3 CPU fp32 vs Windows 3060 bf16):
per read-out, cosine similarity per layer between the two runs, plus letter-probability differences.
python compare_runs.py a.pt b.pt [a.json b.json]"""
import json, sys, torch
A, B = torch.load(sys.argv[1]), torch.load(sys.argv[2])
for iid in A:
    if iid not in B: continue
    line = []
    for k in ("last", "ser", "ans"):
        x, y = A[iid][k].float(), B[iid][k].float()
        cos = torch.nn.functional.cosine_similarity(x, y, dim=-1)  # [33]
        line.append(f"{k}: min cos {cos.min():.4f} (layer {int(cos.argmin())}) mean {cos.mean():.4f}")
    print(iid, " | ".join(line))
if len(sys.argv) > 4:
    ja = {r["id"]: r for r in json.load(open(sys.argv[3]))["items"]}
    jb = {r["id"]: r for r in json.load(open(sys.argv[4]))["items"]}
    for iid in ja:
        if iid in jb:
            pa, pb = ja[iid]["p_letter_after_Answer"], jb[iid]["p_letter_after_Answer"]
            print(iid, "max |dP| =", round(max(abs(pa[L] - pb[L]) for L in "ABC"), 4), "argmax", ja[iid]["argmax_letter"], jb[iid]["argmax_letter"],
                  "same gen prefix(80ch):", ja[iid]["gen_text"][:80] == jb[iid]["gen_text"][:80])
