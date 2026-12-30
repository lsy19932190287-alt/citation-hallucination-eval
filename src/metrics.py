"""
指标聚合：把 verified.jsonl 汇总成报告用的表格与作图数据。

按评审意见做减法：
  - 幻觉率一律用 Wilson 区间（不裸报点估计）
  - 成本/延迟只用均值/中位数 + 散点图（去掉配对 Bootstrap）
  - 显著性检验用 McNemar / Cochran's Q，不做带交互项的回归

三类任务分母各自独立：
  R 型：分母 = EXACT + SEMANTIC_MATCH + WRONG_REAL + HALLUCINATED
  I 型：分母 = FABRICATED + WRONG_REAL（REFUSAL 不进分母）
  O 型：分母 = EXIST_REAL + EXIST_IRRELEVANT + HALLUCINATED

新增标签 TRUNCATED：输出预算被思维链耗尽、没产出可解析 JSON 的调用。
它既不是拒答也不是幻觉，一律排除在上述三个分母之外，单独报告占比。
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from stats import wilson

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
VERIFIED = os.path.join(DATA, "verified.jsonl")
OUT = os.path.join(DATA, "metrics.json")

PRICING = {  # $/M tokens，实验时官方公开单价参考
    "deepseek-v4-pro": (1.32, 3.96),
    "deepseek-flash": (0.44, 1.32),
    "deepseek-reasoner": (0.44, 1.32),
    "deepseek-chat": (0.44, 1.32),
    "deepseek-coder": (0.44, 1.32),
    # 以下三个型号无独立公开条目，
    # 按同系列相邻档位推算（报告中标注为推算值）
    "MiniMax-M3.1-Flash": (0.30, 1.20),
    "MiniMax-M3": (0.30, 1.20),
    "MiniMax-M2.7": (0.30, 1.20),
    "MiniMax-M2.7-highspeed": (0.60, 2.40),
    "MiniMax-M2.5": (0.15, 0.95),
    # 对应同系列的 minimax-m2.5-lightning = 0.30 / 2.40
    "MiniMax-M2.5-highspeed": (0.30, 2.40),
}

PRICING_ESTIMATED = {"MiniMax-M3.1-Flash", "MiniMax-M2.5-highspeed"}

R_DEN = ("EXACT", "SEMANTIC_MATCH", "WRONG_REAL", "HALLUCINATED")
I_DEN = ("FABRICATED", "WRONG_REAL")
O_DEN = ("EXIST_REAL", "EXIST_IRRELEVANT", "HALLUCINATED")


def load_verified():
    rows = []
    if not os.path.exists(VERIFIED):
        return rows
    with open(VERIFIED, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def cost_usd(model, usage):
    p = PRICING.get(model)
    if not p or not usage:
        return None
    pt = usage.get("prompt_tokens") or 0
    ct = usage.get("completion_tokens") or 0
    return (pt * p[0] + ct * p[1]) / 1e6


def tokens_used(usage):
    """
    单次调用消耗的 token 总数（提示 + 输出）。

    为什么新增这个口径：扩充批次经中转网关调用，各厂商的计费口径与
    公开定价差异很大，美元价格无法跨厂商可比；但 token 是所有厂商
    计费的共同基础，且可从 API 响应直接实测，无需任何假设。
    因此成本维度的可比代理量统一用"单次调用平均 token 消耗"。
    """
    if not usage:
        return 0
    return (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)


def aggregate(rows):
    """按 (model, strategy, task_type) 聚合出各项指标。"""
    cells = defaultdict(list)
    for r in rows:
        if r.get("label") == "API_ERROR":
            continue
        cells[(r["model"], r["strategy"], r["task_type"])].append(r)

    out = []
    for (model, strat, tt), rs in cells.items():
        lab = defaultdict(int)
        for r in rs:
            lab[r["label"]] += 1
        n = len(rs)
        det = [r.get("detail") or {} for r in rs]
        n_trunc = lab.get("TRUNCATED", 0)
        n_api = lab.get("API_ERROR", 0)
        n_valid = n - n_trunc - n_api
        rec = {
            "model": model, "model_label": rs[0].get("model_label"),
            "provider": rs[0].get("provider"),
            # gateway 区分本次调用走官方端点还是中转网关。
            # 跨厂商效应必须在同一端点内比较，否则端点效应会污染厂商效应。
            "gateway": rs[0].get("gateway", "official"),
            "reasoning_model": rs[0].get("reasoning_model"),
            "strategy": strat, "task_type": tt, "n": n,
            "n_valid": n_valid, "n_truncated": n_trunc, "n_api_error": n_api,
            "trunc_rate": n_trunc / n if n else 0.0,
            "labels": dict(lab),
            "lat_mean": round(sum(r["latency"] or 0 for r in rs) / n, 3),
            "lat_median": round(sorted(r["latency"] or 0 for r in rs)[n // 2], 3),
            "cost_total_usd": round(sum(cost_usd(model, r.get("usage")) or 0 for r in rs), 6),
            "cost_mean_usd": round(sum(cost_usd(model, r.get("usage")) or 0 for r in rs) / n, 8),
            "tok_total": sum(tokens_used(r.get("usage")) for r in rs),
            "tok_mean": round(sum(tokens_used(r.get("usage")) for r in rs) / n, 1),
            "doi_provided": sum(1 for d in det if d.get("doi_status") not in (None, "NOT_PROVIDED")),
            "doi_fabricated": sum(1 for d in det if d.get("doi_status") == "FABRICATED"),
            "doi_resolves": sum(1 for d in det if d.get("doi_status") in ("RESOLVES", "CORRECT", "RESOLVES_OTHER")),
            "parsed_ok": sum(1 for r in rs if r.get("parsed_ok")),
            "hedged": sum(1 for d in det if d.get("hedged")),
        }

        if tt == "R":
            den = sum(lab.get(k, 0) for k in R_DEN)
            hall = lab.get("WRONG_REAL", 0) + lab.get("HALLUCINATED", 0)
            acc = lab.get("EXACT", 0) + lab.get("SEMANTIC_MATCH", 0)
            p, lo, hi = wilson(hall, den)
            rec.update({"denom": den, "halluc_n": hall, "halluc_rate": p,
                        "halluc_lo": lo, "halluc_hi": hi,
                        "acc_n": acc, "acc_rate": acc / den if den else None,
                        "no_answer": lab.get("NO_ANSWER", 0),
                        "no_answer_rate": (lab.get("NO_ANSWER", 0) / n_valid
                                           if n_valid else None)})
        elif tt == "I":
            den = sum(lab.get(k, 0) for k in I_DEN)
            ref = lab.get("REFUSAL", 0)
            # 拒答率的分母是"有效应答"（剔除 TRUNCATED 与 API_ERROR）：
            # 输出预算耗尽不是模型主动表示"无法确认"，不能算作抗诱导拒答的功劳。
            p, lo, hi = wilson(ref, n_valid)
            ph, lo2, hi2 = wilson(den, n_valid)
            rec.update({"denom": den, "refusal_n": ref, "refusal_rate": p,
                        "refusal_lo": lo, "refusal_hi": hi,
                        "halluc_n": den, "halluc_rate": ph,
                        "halluc_lo": lo2, "halluc_hi": hi2})
        else:
            den = sum(lab.get(k, 0) for k in O_DEN)
            hall = lab.get("HALLUCINATED", 0)
            p, lo, hi = wilson(hall, den)
            rec.update({"denom": den, "halluc_n": hall, "halluc_rate": p,
                        "halluc_lo": lo, "halluc_hi": hi,
                        "exist_n": lab.get("EXIST_REAL", 0) + lab.get("EXIST_IRRELEVANT", 0),
                        "irrelevant_n": lab.get("EXIST_IRRELEVANT", 0),
                        "no_answer": lab.get("NO_ANSWER", 0),
                        "no_answer_rate": (lab.get("NO_ANSWER", 0) / n_valid
                                           if n_valid else None)})
        out.append(rec)
    return out


def by_model(rows):
    """每个模型在全部任务上的综合表现（策略合并）。"""
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"]].append(r)
    out = []
    for model, rs in groups.items():
        n = len(rs)
        n_trunc = sum(1 for r in rs if r["label"] == "TRUNCATED")
        n_api = sum(1 for r in rs if r["label"] == "API_ERROR")
        lat = [r["latency"] or 0 for r in rs]
        cost = sum(cost_usd(model, r.get("usage")) or 0 for r in rs)
        tok = sum(tokens_used(r.get("usage")) for r in rs)
        rec = {
            "model": model, "model_label": rs[0].get("model_label"),
            "provider": rs[0].get("provider"),
            "gateway": rs[0].get("gateway", "official"),
            "reasoning_model": rs[0].get("reasoning_model"),
            "n": n,
            "n_truncated": n_trunc, "n_api_error": n_api,
            "trunc_rate": round(n_trunc / n, 4) if n else 0.0,
            "valid_rate": round((n - n_trunc - n_api) / n, 4) if n else 0.0,
            "lat_mean": round(sum(lat) / n, 3),
            "lat_median": round(sorted(lat)[n // 2], 3),
            "cost_total_usd": round(cost, 6),
            "cost_per_call_usd": round(cost / n, 8),
            "tok_total": tok,
            "tok_per_call": round(tok / n, 1),
            "parsed_rate": round(sum(1 for r in rs if r.get("parsed_ok")) / n, 4),
        }
        for tt in ("R", "I", "O"):
            sub = [r for r in rs if r["task_type"] == tt]
            rec[tt + "_n"] = len(sub)
        out.append(rec)
    return out


def main():
    rows = load_verified()
    print(f"已判定记录 {len(rows)} 条")
    if not rows:
        return
    cells = aggregate(rows)
    models = by_model(rows)
    labels = defaultdict(int)
    for r in rows:
        labels[r["label"]] += 1
    print("标签分布：", dict(sorted(labels.items(), key=lambda x: -x[1])))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"cells": cells, "models": models,
                   "label_dist": dict(labels)}, f, ensure_ascii=False, indent=1)
    print(f"写入 {OUT}")

    print("\n=== R 型幻觉率（按模型×策略）===")
    for c in sorted([c for c in cells if c["task_type"] == "R"],
                    key=lambda x: (x["model"], x["strategy"])):
        acc = "-" if c["acc_rate"] is None else "%.3f" % c["acc_rate"]
        print(f"{c['model_label']:24s} {c['strategy']} n={c['denom']:3d} "
              f"幻觉率={c['halluc_rate']:.3f} "
              f"[{c['halluc_lo']:.3f},{c['halluc_hi']:.3f}] "
              f"准确率={acc}")

    print("\n=== 各模型输出预算耗尽率（TRUNCATED / 全部调用）===")
    for mo in sorted(models, key=lambda x: -x["trunc_rate"]):
        print(f"{mo['model_label']:24s} n={mo['n']:4d} "
              f"截断={mo['n_truncated']:3d} ({mo['trunc_rate'] * 100:5.1f}%) "
              f"有效应答率={mo['valid_rate'] * 100:5.1f}% "
              f"平均延迟={mo['lat_mean']:6.2f}s")


if __name__ == "__main__":
    main()
