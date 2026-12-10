"""check: joint path recomputed from the diagnostic cache == p recorded by the real forward in train6 (A3 arm A / B, selected epoch, GATE)"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from nce import build, match_widths
C = torch.load("out/diag_joint/joint_cache.pt", weights_only=False)
W = match_widths()
for arm in ("A", "B"):
    ep = json.load(open(f"out/a3_{arm}/epochs.json"))["epochs"][arm]["selected_epoch"]
    m = build(arm, W["W_in"], W["H_C"]).cuda().float()
    m.load_state_dict(torch.load(f"out/a3_{arm}/adapter_{arm}_ep{ep}.pt")["state_dict"]); m.eval()
    P = {json.loads(l)["id"]: json.loads(l) for l in open(f"out/a3_{arm}/predictions.jsonl") if json.loads(l)["role"] == "gate"}
    d, am = [], 0
    with torch.no_grad():
        for i, r in P.items():
            mem = C[i]["numeric"] if arm == "A" else C[i]["mem16"]
            _, aux = m({k: v.cuda() for k, v in mem.items()}, C[i]["q"].cuda(), C[i]["c"].cuda())
            p = aux["p"].cpu().numpy(); d.append(np.abs(p - np.array(r["p"])).max()); am += int(p.argmax()) != int(np.argmax(r["p"]))
    print(arm, "epoch", ep, "max|p_cache - p_real|", float(np.max(d)), "mean", float(np.mean(d)), "argmax diff", am, "/", len(P))
