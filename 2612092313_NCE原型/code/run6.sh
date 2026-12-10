#!/bin/bash
cd /home/TSR/diag/2612092313
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "TRAIN6_START $(date '+%F %T')" >> out/gpu_time.log
/home/TSR/.venv/bin/python code/train6.py --model /home/TSR/models/TimeOmni-1-4B --enew /home/TSR/det2/data/e_new/items.jsonl --e3 /home/TSR/det2/data/e3/items.jsonl --items_r4 config/items_r4.jsonl --inter config/intervention_ids.json --out out/train6 > out/train6.log 2>&1
echo "TRAIN6_END $(date '+%F %T') rc=$?" >> out/gpu_time.log
