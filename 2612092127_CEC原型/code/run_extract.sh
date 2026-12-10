#!/bin/bash
cd /home/TSR/diag/2612092127
date "+EXTRACT_START %F %T" >> out/gpu_time.log
/home/TSR/.venv/bin/python code/extract.py --model /home/TSR/models/TimeOmni-1-4B --enew /home/TSR/det2/data/e_new/items.jsonl --e3 /home/TSR/det2/data/e3/items.jsonl --items_r4 config/items_r4.jsonl --inter config/intervention_ids.json --out out/cache > out/extract.log 2>&1
date "+EXTRACT_END %F %T" >> out/gpu_time.log
touch out/EXTRACT_DONE
