"""Writes ../config/lock.json after the smoke tests and before any training step."""
import hashlib, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
lock = {"task": "2612100516_FSSU集合 — round 9: minimal feasible-set-state architecture (one core experiment)",
        "base_model_sha256": "9c5a46ab3f0764725189e9ec881b85847fdb7208e99fdbde0917ecda80b64202",
        "data": "gen9.py seed 20261210; train FF/VF/FV 80 groups each (720 items), dev 20 groups each (180), holdout VV 100 groups (300)",
        "hashes": {"items_r9": sh(f"{HERE}/../config/items_r9.jsonl")},
        "code_hashes": {f: sh(f"{HERE}/{f}") for f in ("gen9.py", "nfw9.py", "train9.py", "eval2.py", "smoke9.py")},
        "training": {"epochs": 2, "why": "recommended; smoke: longest item 1015 tokens 0.69 s fwd+bwd, 24.8 GB peak -> 2 x 720 items ~ 15-25 min per arm",
                     "batch": "6 items = 2 groups (all three items of a group in one step), group order seed 42+epoch, identical for A/B/C; 120 steps/epoch",
                     "optimizer": "AdamW wd .01, clip 1 (global), original weights lr 1e-5 (FP32 masters), new params lr 3e-4, constant lr",
                     "loss_AB": "CE(3 letters) + 0.5*(Huber(l)+Huber(u)) mean over time points (delta .1) + 0.5*(Huber(L)+Huber(U)) (delta .1) [= mean over both endpoints, weight 1 each]",
                     "loss_C": "CE(3 letters)", "B_aggregator": "DeepSets phi 2->32->32, rho 64->32->2 (width fixed in advance, not tuned)",
                     "selection": "max dev three-way BA among epochs with Adet loss <= .02 and H <= same-prompt base on dev; else max-BA epoch kept as failure diagnosis"},
        "smoke_note": "at initialisation a forced delta up to 100x the L16 slot hidden norm does not change the letter logits (full logits change <= 0.62)"}
json.dump(lock, open(f"{HERE}/../config/lock.json", "w"), indent=1)
print("lock", lock["hashes"]["items_r9"][:12])
