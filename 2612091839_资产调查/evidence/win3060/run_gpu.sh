#!/bin/bash
cd /home/TSR/diag/2612091839
until grep -q PULL_DONE pull.log; do sleep 10; done
export DET2_CODE=/home/TSR/diag/2612091839 CUDA_VISIBLE_DEVICES=0
PY=/home/TSR/.venv/bin/python
IT=e3_items.jsonl:1,real_items.jsonl:1
$PY hidden_probe.py --model /home/TSR/models/Qwen3.5-4B --name qwen35_4b --items $IT --device cuda --dtype bfloat16 --gen_tokens 48 --out gpu_qwen35_4b > glog_qwen.txt 2>&1
$PY hidden_probe.py --model /home/TSR/models/TimeOmni-1-4B --name timeomni4b --items $IT --device cuda --dtype bfloat16 --gen_tokens 48 --out gpu_timeomni4b > glog_timeomni.txt 2>&1
$PY hidden_probe.py --model /home/TSR/models/TimeOmni-1-4B --name timeomni4b_sys --items e3_items.jsonl:1 --timeomni_sys 1 --device cuda --dtype bfloat16 --gen_tokens 96 --out gpu_timeomni4b_sys > glog_timeomni_sys.txt 2>&1
nvidia-smi --query-gpu=memory.used --format=csv > gpu_after.txt
touch GDONE
