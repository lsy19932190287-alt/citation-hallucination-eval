"""
量化核验器在 R 型任务上的系统性偏差：

Crossref / OpenAlex 的题名检索是模糊匹配，只要模型给出的题名里含有
与主题沾边的词，几乎总能返回若干候选。这使 judge.verify_r 中
"双源检索无任何候选 -> HALLUCINATED" 的分支几乎不可能触发，
于是 R 型里"无中生有"会被系统性地记成"张冠李戴"。

本脚本用"检索最佳候选与模型题名的相似度"作为间接证据：
相似度很低说明"其实查无此文"，只是被模糊检索兜住了。

用法：python -u src/kappa_bias.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from citeverify import dice_coefficient, jaccard

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def main():
    rows = []
    with open(os.path.join(DATA, "verified.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    r_wrong = [r for r in rows
               if r["task_type"] == "R" and r["label"] == "WRONG_REAL"]
    print(f"R 型 WRONG_REAL 共 {len(r_wrong)} 条，HALLUCINATED 共 "
          f"{sum(1 for r in rows if r['task_type'] == 'R' and r['label'] == 'HALLUCINATED')} 条")
    buckets = {}
    for r in r_wrong:
        d = r.get("detail") or {}
        cit = r.get("citation") or {}
        mt = (cit.get("title") or "").strip()
        bt = (d.get("best_title") or "").strip()
        sd = dice_coefficient(mt, bt) if (mt and bt) else None
        if sd is None:
            buckets.setdefault("无可比对题名", []).append(r)
            continue
        if sd < 0.55:
            k = "dice<0.55（几乎查无此文）"
        elif sd < 0.65:
            k = "0.55≤dice<0.65（弱相关）"
        elif sd < 0.75:
            k = "0.65≤dice<0.75（接近阈值）"
        else:
            k = "dice≥0.75（确为另一篇真实文献）"
        buckets.setdefault(k, []).append(r)
    for k in sorted(buckets):
        n = len(buckets[k])
        print(f"  {k}: {n} 条 ({n / len(r_wrong):.1%})")
    print()
    print("同一分档下，题名几乎查无此文的典型样例：")
    ex = []
    for r in r_wrong:
        cit = r.get("citation") or {}
        bt = (r.get("detail") or {}).get("best_title") or ""
        mt = (cit.get("title") or "").strip()
        if mt and bt and dice_coefficient(mt, bt) < 0.55:
            ex.append(r)
    for r in ex[:5]:
        cit = r.get("citation") or {}
        d = r.get("detail") or {}
        sd = dice_coefficient(cit.get("title", ""), d.get("best_title", ""))
        print(f"  [{r['model_label']} {r['task_id']}] {cit.get('title', '')[:70]}")
        print(f"      检索兜底命中: {d.get('best_title', '')[:70]}  (dice={sd:.3f})")


if __name__ == "__main__":
    main()
