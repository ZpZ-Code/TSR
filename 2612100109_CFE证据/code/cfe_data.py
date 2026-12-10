"""Shared input construction for round 7 (used by the GPU cache builder and the unit tests). Reads only visible fields:
context, question, options, series_text. Supervision fields (labels, margins) are never touched here.

full prompt (value memory): the historical base prompt prompts.chat_prompt(tok, item, 'full') (round-2..6 identical).
  per value: the char span of the original value string inside its series line; L16 hidden states of all tokens overlapping
  the span are averaged with weight = overlap chars / token chars (predefined overlap weighting; a token never spans two values
  in this tokenizer - asserted - but separator-including tokens like ' -' or ' NaN' get weight < 1).
  + visible scalar features per value (NF = 16): signed-log value, within-series z-score (clip +-20), missing mask,
  relative time position r = (t + 0.5)/L, sin/cos(2^k pi r) k = 0..5; + series id. No RSS / modulus / cumulative statistics.
text prompt (constraint query; one per candidate): context with the series-length phrase removed, series names (no values,
  no counts), question, and ONLY the current candidate text (no letters, no other options).
"""
import re

import numpy as np

CANNOT = "Cannot be determined from the given data"
NF = 16
# exactly one match per item is asserted; removes the number of samples / length of the record from the background text
STRIP = {
    "T6_alias": (r"; \d+ samples\)", ")"),
    "T7_clock": (r" \(\d+ samples each\)", ""),
    "T8_room_lag": (r" over \d+ days \(\d+ hours\)", ""),
    "T9_common_driver": (r"\(\d+ steps, ", "("),
    "T10_polarity": (r"\d+ readings, one per minute\.", "One reading per minute."),
    "T11_wrap": (r"\(\d+ readings, exact, no noise\)", "(exact, no noise)"),
    "T12_increments": (r" are given for \d+ days\.", " are given, one per day."),
    "T13_excitation": (r" were recorded for \d+ minutes\.", " were recorded once per minute."),
    "T14_tone": (r"\(\d+ samples, one per second\)", "(one sample per second)"),
    "T15_coincide": (r" for \d+ weeks \(", " ("),
}


def strip_context(item):
    pat, rep = STRIP[item["template"]]
    out, n = re.subn(pat, rep, item["context"])
    assert n == 1, (item["id"], n)
    return out


def candidates(item):
    opt = [(o.split(". ", 1)[0], o.split(". ", 1)[1]) for o in item["options"]]
    return [t for _, t in opt if t != CANNOT]          # display order, letters dropped


def text_prompt(tok, item, cand_text):
    """returns (prompt, spans) with spans = {'constraint': [(s,e),...], 'candidate': (s,e)}"""
    ctx = strip_context(item)
    names = ", ".join(item["series_text"].keys())
    body = f"{ctx}\n\nRecorded series: {names}.\n\nQuestion: {item['question']}\nCandidate answer: {cand_text}"
    prompt = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    b0 = prompt.index(body)
    q0 = b0 + body.index("\n\nQuestion: ") + 2
    q1 = b0 + body.index("\nCandidate answer: ")
    c0 = q1 + len("\nCandidate answer: ")
    spans = {"constraint": [(b0, q0 - 2), (q0, q1)], "candidate": (c0, c0 + len(cand_text))}
    assert prompt[spans["candidate"][0]:spans["candidate"][1]] == cand_text
    return prompt, spans


def tokens_in(offsets, spans):
    idx = []
    for s, e in spans:
        idx += [k for k, (a, b) in enumerate(offsets) if b > a and a < e and b > s]
    return sorted(set(idx))


def value_spans(prompt, item):
    """[(series_id, t, value_string, (s, e))] for every value of every series in the full prompt"""
    d0 = prompt.index("Data (comma-separated values in time order; NaN = missing):\n")
    out, cur = [], d0
    for sid, (name, v) in enumerate(item["series_text"].items()):
        line = f"{name}: {v}"
        p = prompt.index(line, cur)
        pos = p + len(name) + 2
        for t, sv in enumerate(v.split(", ")):
            assert prompt[pos:pos + len(sv)] == sv
            out.append((sid, t, sv, (pos, pos + len(sv))))
            pos += len(sv) + 2
        cur = p + len(line)
    return out


def value_weights(offsets, vspans):
    """per value: list of (token index, weight); also audit counts"""
    import bisect
    starts = [a for a, _ in offsets]
    assert all(x <= y for x, y in zip(starts, starts[1:])), "offsets not sorted"
    W, n_partial, n_multi = [], 0, 0
    owner = {}
    for vi, (_, _, _, (s, e)) in enumerate(vspans):
        ws = []
        k0 = max(0, bisect.bisect_right(starts, s) - 1)
        for k in range(k0, len(offsets)):
            a, b = offsets[k]
            if a >= e:
                break
            if b <= a or b <= s:
                continue
            ov = min(b, e) - max(a, s)
            ws.append((k, ov / (b - a)))
            if ov < b - a:
                n_partial += 1
            if k in owner and owner[k] != vi:
                n_multi += 1
            owner[k] = vi
        assert ws, f"value {vi} has no token"
        W.append(ws)
    return W, {"tokens_partially_outside_value": n_partial, "tokens_spanning_two_values": n_multi}


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def value_features(item):
    """[N_values, NF] float32 and series ids, same order as value_spans"""
    F, S = [], []
    for sid, (name, v) in enumerate(item["series_text"].items()):
        x = np.array([np.nan if t.strip() == "NaN" else float(t) for t in v.split(",")], dtype=np.float64)
        L = len(x); m = np.isfinite(x)
        mu = float(x[m].mean()) if m.any() else 0.0
        sd = float(x[m].std()) if m.any() else 0.0
        r = (np.arange(L) + 0.5) / L
        f = np.zeros((L, NF))
        f[m, 0] = slog(x[m])
        f[m, 1] = np.clip((x[m] - mu) / (sd + 1e-6), -20, 20)
        f[:, 2] = (~m).astype(float)
        f[:, 3] = r
        for k in range(6):
            f[:, 4 + 2 * k] = np.sin(2 ** k * np.pi * r)
            f[:, 5 + 2 * k] = np.cos(2 ** k * np.pi * r)
        F.append(f); S += [sid] * L
    return np.concatenate(F).astype(np.float32), np.array(S, dtype=np.int64)
