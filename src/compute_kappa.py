"""计算 Cohen's kappa：两轮人工裁定之间，以及人工裁定与自动核验器之间。"""
import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from stats import cohens_kappa

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CSV = os.path.join(DATA, "kappa_sample.csv")
OUT = os.path.join(DATA, "kappa_result.json")


def main():
    with open(CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = [r for r in rows if r["passA_label"] and r["passB_label"]]
    print(f"样本 {len(rows)} 条，已双轮裁定 {len(done)} 条")
    if not done:
        return
    a = [r["passA_label"] for r in done]
    b = [r["passB_label"] for r in done]
    auto = [r["auto_label"] for r in done]

    k_ab = cohens_kappa(a, b)
    k_aa = cohens_kappa(auto, a)
    k_ab_auto = cohens_kappa(auto, b)
    agree_ab = sum(1 for x, y in zip(a, b) if x == y) / len(done)
    agree_aa = sum(1 for x, y in zip(auto, a) if x == y) / len(done)
    agree_ab_auto = sum(1 for x, y in zip(auto, b) if x == y) / len(done)
    diff = []
    diff_auto = []
    for r in done:
        if r["auto_label"] != r["passA_label"]:
            diff_auto.append({"sample_id": r["sample_id"],
                              "auto": r["auto_label"],
                              "A": r["passA_label"], "B": r["passB_label"],
                              "model_title": r["model_title"],
                              "gt_title": r["gt_title"],
                              "retrieved_title": r["retrieved_title"]})
        if r["passA_label"] != r["passB_label"]:
            diff.append({"sample_id": r["sample_id"], "auto": r["auto_label"],
                         "A": r["passA_label"], "B": r["passB_label"],
                         "model_title": r["model_title"],
                         "gt_title": r["gt_title"],
                         "retrieved_title": r["retrieved_title"]})
    res = {
        "n": len(done),
        "kappa_AB": round(k_ab, 4),
        "agree_AB": round(agree_ab, 4),
        "kappa_auto_A": round(k_aa, 4),
        "agree_auto_A": round(agree_aa, 4),
        "kappa_auto_B": round(k_ab_auto, 4),
        "agree_auto_B": round(agree_ab_auto, 4),
        "label_dist_A": dict(Counter(a)),
        "label_dist_B": dict(Counter(b)),
        "disagreements": diff,
        "disagreements_auto_A": diff_auto,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"两轮人工裁定 kappa = {k_ab:.4f}（原始一致率 {agree_ab:.2%}）")
    print(f"自动核验器 vs 第一轮人工 kappa = {k_aa:.4f}（一致率 {agree_aa:.2%}）")
    print(f"自动核验器 vs 第二轮人工 kappa = {k_ab_auto:.4f}（一致率 {agree_ab_auto:.2%}）")
    if diff:
        print(f"\n分歧 {len(diff)} 条：")
        for d in diff:
            print(f"  [{d['sample_id']}] 自动={d['auto']} A={d['A']} B={d['B']}")
            print(f"      模型题名: {d['model_title'][:60]}")
            print(f"      标准答案: {d['gt_title'][:60]}")
            print(f"      检索命中: {d['retrieved_title'][:60]}")
    if diff_auto:
        print(f"\n核验器与第一轮人工的分歧 {len(diff_auto)} 条：")
        for d in diff_auto:
            print(f"  [{d['sample_id']}] 自动={d['auto']} 人工={d['A']}")
            print(f"      模型题名: {d['model_title'][:60]}")
            print(f"      标准答案: {d['gt_title'][:60]}")
            print(f"      检索命中: {d['retrieved_title'][:60]}")


if __name__ == "__main__":
    main()
