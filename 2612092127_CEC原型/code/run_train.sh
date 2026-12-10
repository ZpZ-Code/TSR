#!/bin/bash
cd /home/TSR/diag/2612092127
date "+TRAIN_START %F %T" >> out/gpu_time.log
/home/TSR/.venv/bin/python code/train_eval.py --cache out/cache --items_r4 config/items_r4.jsonl --model /home/TSR/models/TimeOmni-1-4B --out out/train > out/train.log 2>&1
date "+TRAIN_END %F %T" >> out/gpu_time.log
touch out/TRAIN_DONE
