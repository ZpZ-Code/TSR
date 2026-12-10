#!/bin/bash
export CUDA_VISIBLE_DEVICES=""
IT=/data/TSR/det2/data/e3/items.jsonl:1,/data/TSR/det2/data/real/items.jsonl:1
/data/TSR/env/bin/python hidden_probe.py --model /data/TSR/models/Qwen3.5-4B --name qwen35_4b --items $IT --device cpu --dtype float32 --threads 24 --gen_tokens 48 --out probe_qwen35_4b > log_qwen.txt 2>&1
/data/TSR/env/bin/python hidden_probe.py --model /data/TSR/models/TimeOmni-1-4B --name timeomni4b --items $IT --device cpu --dtype float32 --threads 24 --gen_tokens 48 --out probe_timeomni4b > log_timeomni.txt 2>&1
/data/TSR/env/bin/python hidden_probe.py --model /data/TSR/models/TimeOmni-1-4B --name timeomni4b_sys --items /data/TSR/det2/data/e3/items.jsonl:1 --timeomni_sys 1 --device cpu --dtype float32 --threads 24 --gen_tokens 96 --out probe_timeomni4b_sys > log_timeomni_sys.txt 2>&1
touch DONE
