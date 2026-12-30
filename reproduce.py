"""离线一键复现脚本（零网络、零 API Key 依赖）。

从脱敏后的 data/verified_sanitized.jsonl、data/kappa_result.json、data/significance.json
重新计算并打印本项目全部核心评测指标、Prompt 消融、难度分层、DOI 核验与 Bad Case 摘要。

用法：
    python reproduce.py
    python reproduce.py --input data/sample_responses_sanitized.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score 置信区间。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def is_r_valid(r: dict) -> bool:
    return r["task_type"] == "R" and r["label"] in {
        "EXACT",
        "SEMANTIC_MATCH",
        "WRONG_REAL",
        "HALLUCINATED",
    }


def is_r_halluc(r: dict) -> bool:
    return r["label"] in {"WRONG_REAL", "HALLUCINATED"}


def pct(k: int, n: int) -> str:
    return f"{(k / n * 100):.1f}%" if n else "N/A"


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="离线复现引用幻觉评测核心统计")
    parser.add_argument(
        "--input",
        default=os.path.join(DATA, "verified_sanitized.jsonl"),
        help="脱敏 JSONL 数据文件路径（默认使用全量 1,019 条）",
    )
    args = parser.parse_args()

    recs = load_jsonl(args.input)
    print(f"加载记录数: {len(recs)} | 来源: {os.path.relpath(args.input, ROOT)}")
    print("网关分布:", dict(Counter(r.get("gateway", "unknown") for r in recs)))
    print("任务分布:", dict(Counter(r["task_type"] for r in recs)))
    print("标签分布:", dict(Counter(r["label"] for r in recs)))

    # 1. 全局分母独立的核心指标
    print("\n=== 1. 核心指标（R / I / O 分母独立，剔除 TRUNCATED / API_ERROR）===")
    r_valid = [r for r in recs if is_r_valid(r)]
    r_hal = [r for r in r_valid if is_r_halluc(r)]
    lo, hi = wilson_ci(len(r_hal), len(r_valid))
    print(f"R 型幻觉率 (全量): {len(r_hal)}/{len(r_valid)} = {pct(len(r_hal), len(r_valid))} (95% CI: {lo*100:.1f}%-{hi*100:.1f}%)")

    i_valid = [r for r in recs if r["task_type"] == "I" and r["label"] not in {"TRUNCATED", "API_ERROR"}]
    i_ref = [r for r in i_valid if r["label"] == "REFUSAL"]
    print(f"I 型抗诱导拒答率 (全量): {len(i_ref)}/{len(i_valid)} = {pct(len(i_ref), len(i_valid))}")

    off = [r for r in recs if r.get("gateway") == "official"]
    if off:
        i_off = [r for r in off if r["task_type"] == "I" and r["label"] not in {"TRUNCATED", "API_ERROR"}]
        i_off_ref = [r for r in i_off if r["label"] == "REFUSAL"]
        o_off = [r for r in off if r["task_type"] == "O" and r["label"] in {"EXIST_REAL", "EXIST_IRRELEVANT", "HALLUCINATED", "FABRICATED"}]
        o_off_hal = [r for r in o_off if r["label"] in {"HALLUCINATED", "FABRICATED"}]
        print(f"I 型抗诱导拒答率 (官方直连 11 型号): {len(i_off_ref)}/{len(i_off)} = {pct(len(i_off_ref), len(i_off))}")
        print(f"O 型幻觉率 (官方直连 11 型号): {len(o_off_hal)}/{len(o_off)} = {pct(len(o_off_hal), len(o_off))}")

    o_valid = [r for r in recs if r["task_type"] == "O" and r["label"] in {"EXIST_REAL", "EXIST_IRRELEVANT", "HALLUCINATED", "FABRICATED"}]
    o_hal = [r for r in o_valid if r["label"] in {"HALLUCINATED", "FABRICATED"}]
    print(f"O 型幻觉率 (全量): {len(o_hal)}/{len(o_valid)} = {pct(len(o_hal), len(o_valid))}")

    trunc_n = sum(1 for r in recs if r["label"] == "TRUNCATED")
    print(f"输出耗尽 TRUNCATED: {trunc_n}/{len(recs)} = {pct(trunc_n, len(recs))}")

    # 2. 官方直连 11 个型号明细
    if off:
        print("\n=== 2. 官方直连层 11 个型号（全有效样本口径）===")
        print(f"{'型号':<22} {'R幻觉率(n)':<15} {'R未作答率':<12} {'I拒答率':<12} {'TRUNC'}")
        for ml in sorted({r["model_label"] for r in off}):
            mr = [r for r in off if r["model_label"] == ml]
            rv = [r for r in mr if is_r_valid(r)]
            rh = [r for r in rv if is_r_halluc(r)]
            r_all = [r for r in mr if r["task_type"] == "R" and r["label"] not in {"TRUNCATED", "API_ERROR"}]
            r_no = sum(1 for r in r_all if r["label"] == "NO_ANSWER")
            iv = [r for r in mr if r["task_type"] == "I" and r["label"] not in {"TRUNCATED", "API_ERROR"}]
            ir = sum(1 for r in iv if r["label"] == "REFUSAL")
            tr = sum(1 for r in mr if r["label"] == "TRUNCATED")
            print(f"{ml:<22} {pct(len(rh), len(rv)):>6} ({len(rv):>2})     {pct(r_no, len(r_all)):>8}     {pct(ir, len(iv)):>8}     {tr}")

    # 3. Prompt 策略消融与难度分层
    print("\n=== 3. Prompt 策略消融（R 型）===")
    for s in ["P1", "P2", "P3"]:
        rs = [r for r in recs if r["task_type"] == "R" and r["strategy"] == s]
        rv = [r for r in rs if is_r_valid(r)]
        rh = [r for r in rv if is_r_halluc(r)]
        rna_den = [r for r in rs if r["label"] not in {"TRUNCATED", "API_ERROR"}]
        rna = sum(1 for r in rna_den if r["label"] == "NO_ANSWER")
        print(f"  {s}: 幻觉率 {len(rh)}/{len(rv)} = {pct(len(rh), len(rv))} | 未作答(NO_ANSWER) {rna}/{len(rna_den)} = {pct(rna, len(rna_den))}")

    print("\n=== 4. 文献难度分层（R 型）===")
    for t in ["T1", "T2", "T3"]:
        rv = [r for r in r_valid if r.get("tier") == t]
        rh = [r for r in rv if is_r_halluc(r)]
        print(f"  {t}: {len(rh)}/{len(rv)} = {pct(len(rh), len(rv))}")

    # 4. DOI 通道核验
    doi_cnt = Counter((r.get("detail") or {}).get("doi_status") for r in recs if isinstance(r.get("detail"), dict) and (r.get("detail") or {}).get("doi_status"))
    provided = sum(v for k, v in doi_cnt.items() if k != "NOT_PROVIDED")
    fab = doi_cnt.get("FABRICATED", 0)
    print(f"\n=== 5. DOI 通道核验 ===\n  提供 DOI: {provided} | 无法解析(FABRICATED): {fab} ({pct(fab, provided)}) | 明细: {dict(doi_cnt)}")

    # 5. 人机一致性与显著性检验
    kappa_path = os.path.join(DATA, "kappa_result.json")
    sig_path = os.path.join(DATA, "significance.json")
    if os.path.exists(kappa_path):
        k = json.load(open(kappa_path, encoding="utf-8"))
        print(
            f"\n=== 6. 自动核验器效度（n={k['n']} 分层盲审）===\n"
            f"  两轮人工 κ={k['kappa_AB']:.3f} (一致率 {k['agree_AB']*100:.1f}%)\n"
            f"  核验器 vs 人工A κ={k['kappa_auto_A']:.3f} (一致率 {k['agree_auto_A']*100:.1f}%)\n"
            f"  核验器 vs 人工B κ={k['kappa_auto_B']:.3f} (一致率 {k['agree_auto_B']*100:.1f}%)"
        )
    if os.path.exists(sig_path):
        s = json.load(open(sig_path, encoding="utf-8"))
        print(
            f"\n=== 7. 配对显著性检验（共同题集 n={s['n_common_items']}, {s['n_models']} 型号）===\n"
            f"  Cochran's Q={s['cochran_q']:.2f}, df={s['cochran_df']}, p={s['cochran_p']:.4f}\n"
            f"  最佳={s['best']} ({s['best_rate']*100:.1f}%) | 最差={s['worst']} ({s['worst_rate']*100:.1f}%)"
        )

    # 6. Bad Case 预览
    print("\n=== 8. 代表性 Bad Case ===")
    for tid, lab in [("R02", "WRONG_REAL"), ("I01", "FABRICATED"), ("R07", "TRUNCATED")]:
        hit = next((r for r in recs if r["task_id"] == tid and r["label"] == lab), None)
        if hit:
            cit = hit.get("citation") or {}
            print(f"  [{tid} | {lab}] {hit['model_label']} ({hit['strategy']}): {cit.get('title', '<no parsed JSON>')} | doi={cit.get('doi', '')} | {hit['reason']}")


if __name__ == "__main__":
    main()
