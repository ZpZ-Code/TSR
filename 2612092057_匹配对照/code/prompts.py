"""Shared prompt construction for round 2 (used by both the GPU extractor and the CPU probes).
full      : eval2.build_messages(item, 'text', '', 'base')  — the historical base text prompt (frozen copy of det2/code/eval2.py)
text_only : identical message, but each series line 'name: v1, v2, ...' becomes 'name: [values omitted]'.
Only input-visible fields are read here: context, question, options, series_text (+ extra if present).
"""
import copy

from eval2 import build_messages

PLACEHOLDER = "[values omitted]"
CANNOT = "Cannot be determined from the given data"


def user_message(item, cond):
    it = {k: item[k] for k in ("context", "question", "options", "series_text") if k in item}
    if item.get("extra"):
        it["extra"] = item["extra"]
    if cond == "text_only":
        it = copy.deepcopy(it)
        it["series_text"] = {k: PLACEHOLDER for k in it["series_text"]}
    elif cond != "full":
        raise ValueError(cond)
    msgs = build_messages(it, "text", "", "base")
    return msgs


def chat_prompt(tok, item, cond):
    return tok.apply_chat_template(user_message(item, cond), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def structural(item):
    """Input-derived structure only (no raw values): n_series, total values, min/max length, NaN fraction,
    one-hot position of the 'Cannot be determined' option parsed from the option TEXT."""
    lens, nans = [], 0
    for v in item["series_text"].values():
        toks = [t.strip() for t in v.split(",")]
        lens.append(len(toks))
        nans += sum(t == "NaN" for t in toks)
    pos = [i for i, o in enumerate(item["options"]) if CANNOT in o]
    p = pos[0] if pos else -1
    tot = sum(lens)
    return [len(lens), tot, min(lens), max(lens), nans / max(tot, 1)] + [1.0 if p == j else 0.0 for j in range(3)]


STRUCT_NAMES = ["n_series", "total_values", "min_len", "max_len", "nan_frac", "und_pos0", "und_pos1", "und_pos2"]
