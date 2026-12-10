#!/bin/bash
# Round-2 extraction launcher (Windows WSL, RTX 3060). Models loaded one after the other.
cd /home/TSR/diag/2612091935
export CUDA_VISIBLE_DEVICES=0
PY=/home/TSR/.venv/bin/python
A="--enew /home/TSR/det2/data/e_new/items.jsonl --e3 /home/TSR/det2/data/e3/items.jsonl --sample sample_list.jsonl --out out"
date '+START %F %T' > out/run.log
$PY code/extract.py --model /home/TSR/models/Qwen3.5-4B --name qwen35_4b $A >> out/run.log 2>&1
$PY code/extract.py --model /home/TSR/models/TimeOmni-1-4B --name timeomni4b $A >> out/run.log 2>&1
date '+END %F %T' >> out/run.log
touch out/RUN_DONE
