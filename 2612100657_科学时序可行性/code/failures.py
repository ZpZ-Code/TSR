"""Collect every wrong / invalid reasoning answer (methods B, Brep, C, D) with the tail of its output -> results/failure_cases.md
python failures.py res/timeomni4b.jsonl res/qwen35_27b.jsonl"""
import json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(paths):
    items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "config/items_sf1.jsonl")}
    md = ["# 推理方法（B/Brep/C/D）的全部错误与无效回答\n", "每条给出输出末尾 600 字符；完整输出在 A3 运行目录。\n"]
    for p in paths:
        recs = [json.loads(l) for l in open(p)]
        model = recs[0]["model"]
        bad = [r for r in recs if r["method"] != "A" and r["pred"] != items[r["key"]]["gold_letter"]]
        cnt = Counter((r["method"], "invalid" if r["pred"] is None else "wrong",
                       "truncated" if r["finish"] == "length" else "") for r in bad)
        md.append(f"\n## {model}：共 {len(bad)} 条\n")
        md.append("计数（方法, 类型, 是否截断）：" + "; ".join(f"{k}: {v}" for k, v in sorted(cnt.items())) + "\n")
        for r in bad:
            it = items[r["key"]]
            md.append(f"### {model} {r['method']} {r['key']}（覆盖 {len(r['ids'])} 题） gold={it['gold_letter']} pred={r['pred']} "
                      f"ratio={it['ratio']:.3f} {'near' if it['near'] else 'far'} finish={r['finish']} tokens={r['n_out_tokens']}\n")
            md.append("```\n" + r["output"][-600:].strip() + "\n```\n")
    (ROOT / "results/failure_cases.md").write_text("\n".join(md))
    print("written", sum(1 for l in md if l.startswith("###")), "cases")


if __name__ == "__main__":
    main(sys.argv[1:])
