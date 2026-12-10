#!/bin/bash
# A3 (A100 80GB, user-approved 2026-12-09 23:50): arms A / B / C in parallel, base evaluated in the A process
cd /data/TSR/diag/2612092313
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/data/TSR/env_train/bin/python
COMMON="--model /data/TSR/models/TimeOmni-1-4B --enew data/e_new_items.jsonl --e3 /data/TSR/det2/data/e3/items.jsonl --items_r4 config/items_r4.jsonl --inter config/intervention_ids.json --budget_min 110"
echo "A3_START $(date '+%F %T')" >> out/gpu_time.log
$PY code/train6.py $COMMON --arms A --out out/a3_A > out/a3_A.log 2>&1 &
$PY code/train6.py $COMMON --arms B --skip_base --out out/a3_B > out/a3_B.log 2>&1 &
$PY code/train6.py $COMMON --arms C --skip_base --out out/a3_C > out/a3_C.log 2>&1 &
wait
echo "A3_END $(date '+%F %T')" >> out/gpu_time.log
