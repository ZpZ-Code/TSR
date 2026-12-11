"""vLLM evaluation of the SF-1 items (real generation, no forced answer prefix, no tools / code execution).

Methods
  A  raw input, thinking OFF, asked to answer directly
  B  raw input, thinking ON, asked to work step by step
  C  standard-unit rendering (degC,min / L,min,L) + B prompt; identical inputs (v1-v3) are generated once and reused
  D  dimensionless rendering (limit = 1) + B prompt; identical inputs (v1-v4) generated once and reused
  Brep  B again on v1 items with another sampling seed (noise floor for answer agreement)
python run_sf1.py --model /data/TSR/models/Qwen3.5-27B --name qwen35_27b --out res/qwen35_27b.jsonl [--limit 2 --max_think 4096]
"""
import argparse, json, os, re, time

SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)   # same Qwen3.5 setting as earlier rounds
TAIL_A = ("Answer directly without showing any calculation. Reply with only one line of the form \"Answer: X\", "
          "where X is A or B.")
TAIL_B = ("Work through the calculation carefully, step by step. End your response with a final line of the form "
          "\"Answer: X\", where X is A or B.")
ANS_RE = re.compile(r"answer\s*[:：]\s*\**\s*\(?\s*([AB])\b", re.I)
BOX_RE = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([AB])\b")
TAG_RE = re.compile(r"<(?:answer|final_decision|final_answer)>\s*\(?\s*([AB])\b", re.I)   # TimeOmni's trained tag formats


def parse(text):
    final = text.split("</think>")[-1]
    for rx in (ANS_RE, TAG_RE, BOX_RE):
        m = rx.findall(final)
        if m:
            return m[-1].upper()
    return None


def user_msg(rend, options, tail):
    head = "Readings:" if rend["lines"][0].startswith("t =") else "Readings (dimensionless):"
    return (rend["context"] + "\n\n" + head + "\n" + "\n".join(rend["lines"]) + "\n\nQuestion: " + rend["question"]
            + "\nOptions:\n" + "\n".join(options) + "\n\n" + tail)


def build_jobs(items):
    jobs = []
    for it in items:
        jobs.append(dict(method="A", key=it["id"], ids=[it["id"]], seed=0, think=False,
                         text=user_msg(it["raw"], it["options"], TAIL_A)))
        jobs.append(dict(method="B", key=it["id"], ids=[it["id"]], seed=0, think=True,
                         text=user_msg(it["raw"], it["options"], TAIL_B)))
        if it["version"] == 1:
            jobs.append(dict(method="Brep", key=it["id"], ids=[it["id"]], seed=1, think=True,
                             text=user_msg(it["raw"], it["options"], TAIL_B)))
    for m, rk in (("C", "std"), ("D", "nondim")):
        uniq = {}
        for it in items:
            txt = user_msg(it[rk], it["options"], TAIL_B)
            uniq.setdefault(txt, []).append(it["id"])
        for txt, ids in uniq.items():
            jobs.append(dict(method=m, key=ids[0], ids=ids, seed=0, think=True, text=txt))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--items", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max_think", type=int, default=16384); ap.add_argument("--max_direct", type=int, default=1024)
    ap.add_argument("--max_model_len", type=int, default=18432); ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=0, help="smoke: keep only the first N groups per task")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("exists, skip", a.out); return
    from vllm import LLM, SamplingParams
    items = [json.loads(l) for l in open(a.items)]
    if a.limit:
        keep = {g for t in "RV" for g in sorted({it["group"] for it in items if it["task"] == t})[: a.limit]}
        items = [it for it in items if it["group"] in keep]
    jobs = build_jobs(items)
    t_load = time.time()
    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, max_num_seqs=128,
              max_num_batched_tokens=16384, seed=0, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
    t_load = time.time() - t_load
    recs, timing = [], {"load_s": round(t_load, 1)}
    for think in (False, True):
        js = [j for j in jobs if j["think"] == think]
        sps = [SamplingParams(max_tokens=a.max_think if think else a.max_direct, seed=j["seed"], **SAMPLING) for j in js]
        t0 = time.time()
        outs = llm.chat([[{"role": "user", "content": j["text"]}] for j in js], sps, use_tqdm=True,
                        chat_template_kwargs={"enable_thinking": think})
        timing[f"think_{think}_s"] = round(time.time() - t0, 1)
        for j, o in zip(js, outs):
            c = o.outputs[0]
            recs.append(dict(model=a.name, method=j["method"], key=j["key"], ids=j["ids"], seed=j["seed"], think=think,
                             max_tokens=a.max_think if think else a.max_direct, finish=c.finish_reason,
                             n_in_tokens=len(o.prompt_token_ids), n_out_tokens=len(c.token_ids),
                             pred=parse(c.text) if c.finish_reason != "length" else None,
                             pred_if_truncated=parse(c.text) if c.finish_reason == "length" else None,
                             prompt=j["text"], output=c.text))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    timing["n_jobs"] = len(recs); timing["out_tokens"] = sum(r["n_out_tokens"] for r in recs)
    json.dump(timing, open(a.out.replace(".jsonl", "_timing.json"), "w"), indent=1)
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
