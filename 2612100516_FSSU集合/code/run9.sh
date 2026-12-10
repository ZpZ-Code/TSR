#!/bin/bash
cd /data/TSR/diag/2612100516
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/data/TSR/env_train/bin/python
C="--model /data/TSR/models/TimeOmni-1-4B --items config/items_r9.jsonl --lock config/lock.json"
echo "RUN_START $(date '+%F %T')" >> out/gpu_time.log
for A in base A B; do $PY code/train9.py $C --arm $A --out out/$A > out/$A.log 2>&1 & sleep 20; done
wait
echo "AB_END $(date '+%F %T')" >> out/gpu_time.log
$PY code/train9.py $C --arm C --out out/C > out/C.log 2>&1
echo "RUN_END $(date '+%F %T')" >> out/gpu_time.log
