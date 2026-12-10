#!/bin/bash
cd /data/TSR/diag/2612100345
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "SMOKE_START $(date '+%F %T')" >> out/gpu_time.log
/data/TSR/env_train/bin/python code/smoke8.py --model /data/TSR/models/TimeOmni-1-4B --items config/items_r8.jsonl --out out/smoke > out/smoke.log 2>&1
echo "SMOKE_END $(date '+%F %T') rc=$?" >> out/gpu_time.log
