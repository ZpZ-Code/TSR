#!/bin/bash
cd /home/TSR/diag/2612092127
date "+POST_START %F %T" >> out/gpu_time.log
/home/TSR/.venv/bin/python code/post_smoke.py --model /home/TSR/models/TimeOmni-1-4B --enew /home/TSR/det2/data/e_new/items.jsonl --e3 /home/TSR/det2/data/e3/items.jsonl --items_r4 config/items_r4.jsonl --train out/train --out out/post > out/post.log 2>&1
date "+POST_END %F %T" >> out/gpu_time.log
touch out/POST_DONE
