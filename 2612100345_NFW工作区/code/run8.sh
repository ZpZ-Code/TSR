#!/bin/bash
# A3 single A100 80GB: base eval + arms A/B/C in parallel (smoke peak ~16 GB each), then the native continuation smoke
cd /data/TSR/diag/2612100345
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/data/TSR/env_train/bin/python
C="--model /data/TSR/models/TimeOmni-1-4B --items config/items_r8.jsonl --lock config/lock.json --epochs 2"
echo "RUN_START $(date '+%F %T')" >> out/gpu_time.log
for A in base A B C; do
  $PY code/train8.py $C --arm $A --out out/$A > out/$A.log 2>&1 &
  sleep 20
done
wait
echo "TRAIN_END $(date '+%F %T')" >> out/gpu_time.log
for A in A B; do
  E=$($PY -c "import json;print(json.load(open('out/$A/summary.json'))['info']['selected_epoch'])")
  $PY code/gen8.py --model /data/TSR/models/TimeOmni-1-4B --items config/items_r8.jsonl --ckpt out/$A/ckpt_${A}_ep$E.pt --arm $A --out out/gen_$A.json > out/gen_$A.log 2>&1
done
echo "RUN_END $(date '+%F %T')" >> out/gpu_time.log
