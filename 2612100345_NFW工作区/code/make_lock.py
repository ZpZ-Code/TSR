"""Writes ../config/lock.json after the smoke tests and before any training step."""
import hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
lock = {
    "task": "2612100345_NFW工作区 — round 8: native feasibility workspace, internal joint learning",
    "locked_after_smoke_before_training": True,
    "base_model": "TimeOmni-1-4B, A3 /data/TSR/models/TimeOmni-1-4B/model.safetensors",
    "base_model_sha256": "9c5a46ab3f0764725189e9ec881b85847fdb7208e99fdbde0917ecda80b64202",
    "data": {"train": "R7 train of T6/T7/T8/T9/T10/T13 = 739 + 108 counterfactual variants (pairs: T7 30, T8 30, T9 18, T13 30; T6/T10 none feasible)",
             "dev15": "all 160 T15 items (checkpoint selection: three-way BA, ties -> earlier)", "dev15_cf": "20 T15 counterfactual variants (evaluation only)",
             "idev6": "R7 idev of the six training templates, 221 (reported only)", "holdout": "R4 T11/T12/T14, 120 (never used for selection)",
             "visible criteria": "appended 'Consistency rule' paragraph per template (data8.py); identical for base, strong reminder, A, B, C",
             "re-judge": "1240/1240 agree with round 7; exclusion rule (any disagreement -> drop) removed 0 items"},
    "hashes": {"items_r8": sh(f"{HERE}/../config/items_r8.jsonl")},
    "code_hashes": {f: sh(f"{HERE}/{f}") for f in ("data8.py", "nfw.py", "train8.py", "eval2.py", "smoke8.py", "gen8.py")},
    "training": {"epochs": 2, "why": "suggested value; smoke: 0.67 s fwd+bwd on the longest item, ~16 GB peak -> 2 epochs x 847 items ~ 15 min per arm",
                 "batch": "8 items per optimizer step (gradient accumulation of batch-1 forwards; pair ends in the same step); unit order seed 42+epoch, identical for A/B/C",
                 "optimizer": "AdamW wd 0.01, clip 1.0 (global over all trainable); original weights lr 1e-5 (FP32 masters, BF16 working copy); registers + heads lr 3e-4; constant lr",
                 "loss": "CE(3 letters) + 0.5 mean BCE(2 candidates) + 0.5 CE(4 states) + 0.25 pair hinge max(0, 1-(s_pos-s_neg)) on flipped candidates (mean over the batch's pairs)",
                 "precision": "BF16 model, activation checkpointing on all decoder layers except layers[23] (read-out hook)",
                 "seed": 42, "arms": {"A": "registers + layers[12:16],[20:24] unfrozen", "B": "registers, LLM frozen", "C": "no registers, same unfrozen layers, heads at candidate text ends + last position"}},
    "evaluation": "three-way (argmax over ' A',' B',' C') and full-vocabulary next token at 'Answer:'; base + fixed strong reminder (eval2 REMINDER) on the original model",
}
json.dump(lock, open(f"{HERE}/../config/lock.json", "w"), indent=1, ensure_ascii=False)
print("lock written", lock["hashes"]["items_r8"][:12])
