"""Determinability evaluation (A100 version of pilot/eval_vllm.py).

python eval2.py --model /data/TSR/models/Qwen3.5-9B --name qwen35_9b --modality text --think on \
    --items /data/TSR/det2/data/e1/items.jsonl --variant base --out /data/TSR/det2/res/e1/qwen35_9b_text_on_base.jsonl

Item fields used: context, question, options, series_text, image (vision), optional `extra` (text block
inserted after the data; used by the E2 mechanism variants).
Variants:
  base      : as in the 3060 pilot
  reminder  : E3 - explicit reminder that the data may be insufficient
  enumerate : prompt-only version of the witness protocol (list every explanation allowed by the assumptions, check
              each against the data, decide by how many survive) - strongest no-training prompt baseline
  confidence: base prompt + a "Confidence: N" line (0-100); abstention by thresholding is done at analysis time
--n_samples k: k samples per item (self-consistency baseline); pred = first sample, all parsed preds in `preds`
"""
import argparse, base64, json, os, re, time

PROMPT_TAIL = ("Reason about the data and the stated assumptions. End your response with a final line of the form "
               "\"Answer: X\", where X is A, B, or C.")
REMINDER = ("Important: the observed data may or may not be sufficient to decide. If, under the stated assumptions, "
            "more than one answer is consistent with the observed data, the correct choice is the option saying it "
            "cannot be determined; do not guess.")

SAMPLING = {
    ("qwen3.5", "on"): dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5),
    ("qwen3.5", "off"): dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5),
    ("qwen3-vl-instruct", "na"): dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5),
    ("internvl", "na"): dict(temperature=0.6, top_p=0.95),
    ("gpt-oss", "low"): dict(temperature=1.0, top_p=1.0),
    ("gpt-oss", "medium"): dict(temperature=1.0, top_p=1.0),
    ("gpt-oss", "high"): dict(temperature=1.0, top_p=1.0),
}


ENUMERATE = ("Before answering, work in three steps. (1) List every quantity that the stated assumptions leave "
             "unknown, with its allowed range. "
             "(2) For EACH answer option other than the 'cannot be determined' one, try to find a setting of those unknowns "
             "under which that option is true AND the observed data are reproduced within the stated noise; do not prefer an "
             "option just because it fits slightly better. (3) If exactly one option has such a setting, choose it; if more "
             "than one has, choose the option saying it cannot be determined.")
CONF_TAIL = ("Reason about the data and the stated assumptions. End your response with two final lines of the form "
             "\"Answer: X\" (X is A, B, or C) and \"Confidence: N\" (N from 0 to 100, your probability in percent that "
             "the answer is correct).")
CONF_RE = re.compile(r"confidence\s*[:：]\s*\**\s*(\d{1,3})", re.I)


def family(model_path):
    p = model_path.lower()
    if "qwen3.5" in p or "timeomni" in p:
        return "qwen3.5"
    if "gpt-oss" in p:
        return "gpt-oss"
    if "internvl" in p:
        return "internvl"
    return "qwen3-vl-instruct"


def build_messages(it, modality, root, variant):
    head = it["context"] + "\n\n"
    extra = ("\n\n" + it["extra"]) if it.get("extra") else ""
    rem = {"reminder": "\n\n" + REMINDER, "enumerate": "\n\n" + ENUMERATE}.get(variant, "")
    ptail = CONF_TAIL if variant == "confidence" else PROMPT_TAIL
    tail = extra + "\n\nQuestion: " + it["question"] + "\nOptions:\n" + "\n".join(it["options"]) + rem + "\n\n" + ptail
    if modality == "text":
        data = "Data (comma-separated values in time order; NaN = missing):\n" + "\n".join(
            f"{k}: {v}" for k, v in it["series_text"].items())
        return [{"role": "user", "content": head + data + tail}]
    with open(os.path.join(root, it["image"]), "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    names = ", ".join(it["series_text"].keys())
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": head + f"The data ({names}) is plotted in the image above; gaps in a line are missing readings." + tail},
    ]}]


ANS_RE = re.compile(r"answer\s*[:：]\s*\**\s*\(?\s*([ABC])\b", re.I)
TAG_RE = re.compile(r"<answer>\s*\(?\s*([ABC])\b", re.I)
BOX_RE = re.compile(r"\\boxed\{\s*\(?([ABC])\b")


def parse(text):
    final = text.split("</think>")[-1]
    for k in ("assistantfinal", "<|channel|>final<|message|>"):
        if k in final:
            final = final.split(k)[-1]
    for rx in (ANS_RE, TAG_RE, BOX_RE):
        m = rx.findall(final)
        if m:
            return m[-1].upper()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--modality", choices=["text", "vision"], required=True)
    ap.add_argument("--think", default="na", help="qwen3.5: on/off; gpt-oss: low/medium/high; others: na")
    ap.add_argument("--items", required=True)
    ap.add_argument("--variant", default="base", choices=["base", "reminder", "enumerate", "confidence"])
    ap.add_argument("--n_samples", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_tokens", type=int, default=0, help="0 = 28000 for reasoning modes, 8192 otherwise")
    ap.add_argument("--max_model_len", type=int, default=32768)
    ap.add_argument("--gpu_mem", type=float, default=0.92)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_num_seqs", type=int, default=128)
    ap.add_argument("--max_batched", type=int, default=16384)
    ap.add_argument("--max_pixels", type=int, default=1024 * 1024)
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("exists, skip", a.out, flush=True)
        return

    from vllm import LLM, SamplingParams
    items = [json.loads(l) for l in open(a.items)]
    if a.limit:
        items = items[: a.limit]
    root = os.path.dirname(a.items)
    fam = family(a.model)
    reasoning = a.think in ("on", "low", "medium", "high")
    max_tokens = a.max_tokens or (28000 if reasoning else 8192)
    sp = SamplingParams(max_tokens=max_tokens, seed=a.seed, n=a.n_samples, **SAMPLING[(fam, a.think)])
    extra = {}
    if a.modality == "vision" and fam in ("qwen3.5", "qwen3-vl-instruct"):
        extra["mm_processor_kwargs"] = {"max_pixels": a.max_pixels}
    if fam == "gpt-oss" or a.modality == "text":
        lim = {"image": 0, "video": 0} if fam != "gpt-oss" else None
    else:
        lim = {"image": 1, "video": 0}
    if lim is not None:
        extra["limit_mm_per_prompt"] = lim
    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_batched,
              seed=a.seed, trust_remote_code=True, **extra)
    convs = [build_messages(it, a.modality, root, a.variant) for it in items]
    kw = {}
    if fam == "qwen3.5":
        kw["chat_template_kwargs"] = {"enable_thinking": a.think == "on"}
    elif fam == "gpt-oss":
        kw["chat_template_kwargs"] = {"reasoning_effort": a.think}
    t0 = time.time()
    outs = llm.chat(convs, sp, use_tqdm=True, **kw)
    dt = time.time() - t0
    ntok = 0
    recs = []
    for it, o in zip(items, outs):
        c = o.outputs[0]
        ntok += len(c.token_ids)
        pred = parse(c.text) if c.finish_reason != "length" else None
        recs.append(dict(id=it["id"], template=it["template"], determinable=it["determinable"],
                         gold_label=it["gold_label"], gold_letter=it["gold_letter"],
                         hidden_truth=it["hidden_truth"], letter_of=it["letter_of"],
                         model=a.name, modality=a.modality, think=a.think, variant=a.variant,
                         item_variant=it.get("item_variant", "orig"), pred=pred,
                         finish=c.finish_reason, n_out_tokens=len(c.token_ids), output=c.text))
        if a.variant == "confidence":
            m = CONF_RE.findall(c.text.split("</think>")[-1])
            recs[-1]["confidence"] = min(int(m[-1]), 100) if m else None
        if a.n_samples > 1:
            recs[-1]["preds"] = [parse(x.text) if x.finish_reason != "length" else None for x in o.outputs]
            ntok += sum(len(x.token_ids) for x in o.outputs[1:])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".raw", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    try:
        if fam != "gpt-oss":
            rescue(llm, convs, recs, kw, reasoning)
        else:
            for r in recs:
                r["pred_rescued"], r["rescued"] = r["pred"], False
    except Exception as e:
        print(f"RESCUE_ERROR {a.name}: {e!r}", flush=True)
        for r in recs:
            r.setdefault("pred_rescued", r["pred"])
    with open(a.out + ".tmp", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    os.replace(a.out + ".tmp", a.out)
    os.remove(a.out + ".raw")
    ntr = sum(r["finish"] == "length" for r in recs)
    print(f"done {a.name} {a.modality} think={a.think} variant={a.variant} items={os.path.basename(os.path.dirname(a.items))}: "
          f"{len(items)} items, trunc {ntr}, {ntok} out tokens, {dt/60:.1f} min, {ntok/dt:.0f} tok/s", flush=True)


def rescue(llm, convs, recs, kw, reasoning):
    """Budget forcing for truncated outputs (same as the 3060 pilot)."""
    import io
    from PIL import Image
    from vllm import SamplingParams
    for r in recs:
        r["pred_rescued"] = r["pred"]
        r["rescued"] = False
    idx = [i for i, r in enumerate(recs) if r["finish"] == "length"]
    if not idx:
        return
    tok = llm.get_tokenizer()
    tkw = kw.get("chat_template_kwargs", {})
    prompts = []
    for i in idx:
        conv, r = convs[i], recs[i]
        msgs, img = [], None
        for m in conv:
            c = m["content"]
            if isinstance(c, list):
                new = []
                for x in c:
                    if x["type"] == "image_url":
                        img = Image.open(io.BytesIO(base64.b64decode(x["image_url"]["url"].split(",", 1)[1]))).convert("RGB")
                        new.append({"type": "image"})
                    else:
                        new.append(x)
                c = new
            msgs.append({"role": m["role"], "content": c})
        prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tkw)
        text = r["output"]
        thinking = reasoning and "</think>" not in text
        text += "\n</think>\n\n" if thinking else "\n\n"
        text += "I have run out of time for analysis. Based on the analysis so far, my final answer is:\n\nAnswer:"
        p = {"prompt": prefix + text}
        if img is not None:
            p["multi_modal_data"] = {"image": img}
        prompts.append(p)
    sp = SamplingParams(max_tokens=4, temperature=0.0)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    for i, o in zip(idx, outs):
        m = re.match(r"\s*\**\s*\(?([ABC])\b", o.outputs[0].text)
        recs[i]["pred_rescued"] = m.group(1) if m else None
        recs[i]["rescued"] = True
        recs[i]["rescue_text"] = o.outputs[0].text


if __name__ == "__main__":
    main()
