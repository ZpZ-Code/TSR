"""Writes ../config/lock.json (all settings fixed before any GPU work) incl. sha256 of the data list, item banks, generators and code."""
import hashlib, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
GEN = "/data/datasets/zpz/warehouse/TSC/det2/code/"
lock = {
    "task": "2612100109_CFE证据 — round 7: candidate-conditioned constraint-evidence (CFE) module, evidence only (no answer feedback training)",
    "locked_before_any_GPU_work": True,
    "question": "On richer historical-mechanism training data, does candidate-conditioned constraint/time-series evidence interaction plus continuous "
                "feasibility-margin supervision learn cross-template compatibility better than a plain evidence readout and than text only?",
    "data": {
        "pool (train + internal dev)": "e_new T6_alias/T7_clock/T8_room_lag/T9_common_driver + e3 T10_polarity/T13_excitation/T15_coincide = 1120 items "
                                       "(T10 was a round-4..6 GATE template: now training data; no claim of an independent GATE any more)",
        "held-out development set": "fixed round-4 list, templates T11_wrap/T12_increments/T14_tone = 120 items (40 each); never used for any selection",
        "families (pre-registered, reported separately)": {"T11_wrap/T12_increments": "may share the accumulation (cumulative sum) mechanism with each other",
                                                           "T14_tone": "shares the sinusoid least-squares fitting family with T6_alias (training)"},
        "internal dev": "seed 42, per template background groups (context sha256) added in random order until >= 20 % of the template's items and both "
                        "candidate classes present; exact-series duplicates across train/idev dropped from idev (none found). Result: T6 32, T7 32, "
                        "T8 59 (only 5 background groups), T9 32, T10 34, T13 32, T15 32; train 867 items / 1734 candidates",
        "boundary audit": "train/idev/holdout share no item id, background group or exact series hash (asserted)",
        "labels": "candidate consistency re-judged with the generators' own criteria on the VISIBLE 2-decimal series and the stated constraints "
                  "(data7.py); agrees with the stored checks for 2480/2480 candidates",
        "margins": "signed, positive = feasible; normalised by the threshold of the same inequality (chi2 RSS bound sigma^2*chi2.ppf(q, n-k), T9 jump "
                   "bound 0.6, T10 rise bound 0.4, T15 step bound 0.4) or by the allowed range (T7 offset D, T11 modulus 1000, T12 start interval b-a); "
                   "OR over a parameter space = max, AND = min; target = tanh(m_norm); mask (binary label only) if |m_norm| < 0.01 or exactly on a "
                   "strict boundary (none occurred). All 7 training templates have continuous margins (1734 valid train candidates). Formulas per "
                   "candidate stored in items_r7.jsonl; examples in results/data/examples.json",
        "visibility": "all criteria use only visible values and constraints stated in context/question/options, plus the verifiers' fixed conventions "
                      "not stated in the text: chi2 quantile 0.999 (all RSS criteria) and the T7 onset threshold |x| > 0.5"},
    "inputs (cache7.py, frozen TimeOmni-1-4B bf16, layers[15] output = L16)": {
        "value memory": "full historical prompt; per original value string the overlap-weighted mean of the L16 states of the tokens covering its char "
                        "span (weight = overlap chars / token chars; no token spans two values - tested on all 1240 items; 52,080 separator-including "
                        "tokens get weight 0.5) + visible features [signed-log value, within-series z (clip +-20), missing mask, r=(t+0.5)/L, "
                        "sin/cos(2^k pi r), k=0..5] + series id; no RSS / modulus / cumulative statistics",
        "constraint query": "separate value-free text prompt per candidate: context with the length phrase removed (one regex per template, exactly one "
                            "match asserted, length number absent - tested), series names, question, 'Candidate answer: <text>' (no letters, no other "
                            "options); constraint tokens = context+names+question, candidate tokens = candidate text; both read at L16",
        "cache": "single version r7-cache-1; sha256 recorded in cache_audit.json and re-checked by train7.py"},
    "module (cfe.py)": {
        "d": 128, "heads": 4,
        "A": "q_ik = LN(P_q u_k + c_i), c_i = mean of projected candidate tokens; shared cross-attention over [null; value memory] -> e_ik; shared MLP"
             "([e,q,e*q]) 384->256->128 -> g_ik; z_i = [mean_k g, max_k g]; shared head 256->128->1 -> s_i; p_i = sigmoid(s_i); tanh(s_i) = margin "
             "prediction; joint 4-state probs (1-p1)(1-p2), p1(1-p2), (1-p1)p2, p1 p2 (independent-factor approximation); 00 is reported as an "
             "anomaly, not as correct abstention",
        "B": "A architecture, candidate BCE only",
        "C": "plain readout: same memory and candidate condition; mean-pooled constraint query + candidate condition -> ONE shared cross-attention -> "
             "MLP([e,q,e*q]) 384->256->256->1; width 256 chosen once by parameter matching",
        "D": "A with the memory = only the learnable null token (no value input; the unused memory projections are kept so the parameter count equals A)",
        "params": {"A": 1217281, "B": 1217281, "C": 1217409, "D": "1217281 (886,529 used; memory projections unused)"},
        "z_i": "kept for later internal feedback; not routed to the answer in this round; no abstention gate trained"},
    "training (train7.py)": {
        "losses": "A, C, D: mean candidate BCE + 0.5 * Huber(tanh(s_i), tanh(m_norm), delta 0.2) over valid margins (0 if none); B: BCE only",
        "optimiser": "AdamW lr 3e-4 wd 0.01, batch 8 items (= effective batch 8, 16 candidates), grad clip 1.0, 20 epochs, seeds 42 and 43 (init + data order)",
        "selection": "epoch with the highest internal-dev macro (over the 7 templates) candidate AUROC, ties -> earlier; held-out evaluated only at the "
                     "selected epoch",
        "single configuration": "no search over layers, loss weights or architecture"},
    "evaluation": {
        "per split (train / internal dev / held-out) and per template + macro": "candidate AUROC, AUPRC, BCE; 4-state confusion; joint-state accuracy on "
            "determinable items; share predicted 11 / 00; margin MAE and sign agreement (valid margins only); integer denominators; full-precision "
            "logits saved; constant prior fitted on train candidates only",
        "screening (held-out, A)": ["pooled candidate AUROC >= 0.65", "determinable joint-state accuracy >= 0.40",
                                    "AUROC_A - max(AUROC_C, AUROC_D) >= +0.05 (stronger by point estimate)", "AUROC_A - AUROC_B > 0"],
        "bootstrap": "1000 reps, default_rng(42), resampling background groups within template, paired across arms, per seed; intervals crossing 0 or a "
                     "result driven by one template -> 'uncertain'; T14 family reported separately",
        "memory interventions (A seed 42, held-out only)": "(i) fixed matched replacement memory from another held-out item of the same template, same "
            "series count, nearest total length (|dL| <= 20 %, no self-pairs; unmatched recorded); (ii) null memory; candidate text unchanged; report "
            "AUROC drop and joint-state changes; a mismatched memory is NOT a label-preserving counterfactual"},
    "not done": "no answer routing, no QA conversion, no e4/real, no new final test, no free generation",
    "compute": "Windows RTX 3060 (budget 2 h total). Cache: ~3,700 L16-only forwards (estimated 10-20 min); training on cached states "
               "(estimated < 10 min for 8 runs). A3 only if the 3060 cannot finish.",
    "hashes": {"e_new": "56af414cd7c99dd6773d12c70d0538a885acfc3afee92bdb1a88b54f517957aa",
               "e3": "027ffc7aa2edf56f22d52771038491875e18ddab868cb62dfd9e8d08a08ac75e",
               "items_r7": sh(f"{HERE}/../config/items_r7.jsonl"),
               **{g: sh(GEN + g) for g in ("gen_items.py", "gen_items2.py", "gen_items3.py")}},
    "code_hashes": {f: sh(f"{HERE}/{f}") for f in ("cfe_data.py", "prompts.py", "eval2.py", "cache7.py", "cfe.py", "batch7.py", "train7.py",
                                                    "data7.py", "test_cfe.py", "test_align.py")},
}
json.dump(lock, open(f"{HERE}/../config/lock.json", "w"), indent=1, ensure_ascii=False)
print("lock written; items_r7", lock["hashes"]["items_r7"][:12])
