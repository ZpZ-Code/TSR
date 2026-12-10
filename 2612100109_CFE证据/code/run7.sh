#!/bin/bash
# Windows 3060: unit tests -> cache -> real-cache unit tests -> training (A/B/C/D x seeds 42/43)
cd /home/TSR/diag/2612100109
PY=/home/TSR/.venv/bin/python
M=/home/TSR/models/TimeOmni-1-4B; EN=/home/TSR/det2/data/e_new/items.jsonl; E3=/home/TSR/det2/data/e3/items.jsonl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "R7_START $(date '+%F %T')" >> out/gpu_time.log
$PY code/test_cfe.py --out out/test_cfe_synthetic.json > out/test_cfe_synthetic.log 2>&1 || { echo "R7_FAIL unit tests $(date '+%F %T')" >> out/gpu_time.log; exit 1; }
$PY code/test_align.py --model $M --enew $EN --e3 $E3 --items_r7 config/items_r7.jsonl --out out/test_align.json > out/test_align.log 2>&1 || { echo "R7_FAIL align $(date '+%F %T')" >> out/gpu_time.log; exit 1; }
echo "CACHE_START $(date '+%F %T')" >> out/gpu_time.log
$PY code/cache7.py --model $M --enew $EN --e3 $E3 --items_r7 config/items_r7.jsonl --lock config/lock.json --out out > out/cache7.log 2>&1 || { echo "R7_FAIL cache $(date '+%F %T')" >> out/gpu_time.log; exit 1; }
echo "CACHE_END $(date '+%F %T')" >> out/gpu_time.log
$PY code/test_cfe.py --cache out/cache_r7.pt --items config/items_r7.jsonl --out out/test_cfe_realcache.json > out/test_cfe_realcache.log 2>&1 || { echo "R7_FAIL realcache tests $(date '+%F %T')" >> out/gpu_time.log; exit 1; }
echo "TRAIN_START $(date '+%F %T')" >> out/gpu_time.log
$PY code/train7.py --cache out/cache_r7.pt --audit out/cache_audit.json --items_r7 config/items_r7.jsonl --lock config/lock.json --out out/train > out/train7.log 2>&1 || { echo "R7_FAIL train $(date '+%F %T')" >> out/gpu_time.log; exit 1; }
echo "R7_END $(date '+%F %T')" >> out/gpu_time.log
