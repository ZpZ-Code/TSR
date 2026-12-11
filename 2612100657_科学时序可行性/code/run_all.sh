#!/bin/bash
# full run on A3 (one A100): TimeOmni-1-4B then Qwen3.5-27B, sequential
cd /data/TSR/diag/2612100657
PY=/data/TSR/env_train/bin/python
export CUDA_VISIBLE_DEVICES=0
date -u +"START %F %T" > logs/wall.txt
$PY run_sf1.py --model /data/TSR/models/TimeOmni-1-4B --name timeomni4b --items items_sf1.jsonl --out res/timeomni4b.jsonl > logs/timeomni4b.log 2>&1
date -u +"MID %F %T" >> logs/wall.txt
$PY run_sf1.py --model /data/TSR/models/Qwen3.5-27B --name qwen35_27b --items items_sf1.jsonl --out res/qwen35_27b.jsonl > logs/qwen35_27b.log 2>&1
date -u +"END %F %T" >> logs/wall.txt
