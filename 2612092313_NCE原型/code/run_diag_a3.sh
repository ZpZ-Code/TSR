#!/bin/bash
# post-hoc joint-path diagnostic on A3 (A100). phase 1 cache, phase 2: 4 variants x 2 optimisers x 3 seeds (4 parallel workers)
cd /data/TSR/diag/2612092313
PY=/data/TSR/env_train/bin/python
D=out/diag_joint
mkdir -p $D
echo "DIAG_START $(date '+%F %T')" >> out/gpu_time.log
$PY code/diag_joint.py cache --model /data/TSR/models/TimeOmni-1-4B --enew data/e_new_items.jsonl --e3 /data/TSR/det2/data/e3/items.jsonl --items_r4 config/items_r4.jsonl --out $D > $D/cache.log 2>&1 || { echo "DIAG_CACHE_FAIL" >> out/gpu_time.log; exit 1; }
for v in A B A_nomem A_shuf; do (for o in locked fast; do for s in 42 43 44; do $PY code/diag_joint.py train --out $D --variant $v --opt $o --seed $s; done; done > $D/train_$v.log 2>&1) & done
wait
echo "DIAG_END $(date '+%F %T')" >> out/gpu_time.log
