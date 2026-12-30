"""
模型间差异的配对显著性检验：McNemar（两两比较）与 Cochran's Q（k 模型总体比较）。

统计口径：
  - 只用 R 型任务，因为 R 型有唯一标准答案，"是否犯幻觉"是二值且可配对比较的；
  - 只保留判为 EXACT / SEMANTIC_MATCH / WRONG_REAL / HALLUCINATED 的记录，
    NO_ANSWER（拒答）与 TRUNCATED（输出预算耗尽）不参与比较
    —— 它们不是"答对"也不是"答错"，混进来会污染配对检验；
  - McNemar 用精确二项分布（binomial），小样本下比渐近卡方更可靠。
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from stats import cochran_q, mcnemar_exact

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
VERIFIED = os.path.join(DATA, "verified.jsonl")
OUT = os.path.join(DATA, "significance.json")
R_OK = ("EXACT", "SEMANTIC_MATCH", "WRONG_REAL", "HALLUCINATED")


def main():
    rows = []
    with open(VERIFIED, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    # model -> {item: 1/0}
    # 官方直连层：11 个模型 × 3 策略 × 21 题，覆盖完整，
    # 是"策略效应 / 档位效应"的检验对象。
    vecs = defaultdict(dict)
    # 网关层：各配置覆盖的题目不等，只能在"公共题集"上比较，
    # 口径见 data/gateway_scope.json。
    gvecs = defaultdict(dict)
    labels = {}
    scope_path = os.path.join(DATA, "gateway_scope.json")
    scope = {}
    if os.path.exists(scope_path):
        with open(scope_path, encoding="utf-8") as f:
            scope = json.load(f)
    g_sel = (scope.get("chosen") or {}).get("R_main") or {}
    g_tasks = set(g_sel.get("tasks") or [])
    g_models = set(g_sel.get("configs") or [])
    for r in rows:
        if r["task_type"] != "R" or r.get("label") not in R_OK:
            continue
        item = f"{r['task_id']}|{r['strategy']}"
        val = 1 if r["label"] in ("WRONG_REAL", "HALLUCINATED") else 0
        if r.get("gateway", "official") == "relay_gateway":
            # 网关层统一用 P3 提示词：各配置补题时只跑了 P3，
            # 若把 P1/P2 也放进交集，交集会被个别配置的历史调用压到几乎为空。
            if (r["model"] in g_models and r["task_id"] in g_tasks
                    and r.get("strategy") == "P3"):
                gvecs[r["model"]][item] = val
            continue
        vecs[r["model"]][item] = val
        labels[r["model"]] = r.get("model_label") or r["model"]
    for r in rows:
        labels.setdefault(r["model"], r.get("model_label") or r["model"])
    models = sorted(vecs)
    print("官方直连层参与比较的模型:", [labels[m] for m in models])
    for m in models:
        print(f"  {labels[m]:24s} 有效配对 {len(vecs[m])}")

    # Cochran's Q：11 个模型共同覆盖的题目集合
    common = set(vecs[models[0]])
    for m in models[1:]:
        common &= set(vecs[m])
    print(f"\nCochran's Q：{len(models)} 模型共同覆盖 {len(common)} 个题-策略配对")
    groups = [[vecs[m][i] for i in sorted(common)] for m in models]
    q, pq = cochran_q(groups)
    print(f"  Q = {q:.3f}, df = {len(models) - 1}, p = {pq:.5f}")

    # McNemar：与幻觉率最高模型逐一配对比较
    rates = {m: sum(vecs[m][i] for i in common) / len(common) for m in models}
    worst = max(rates, key=lambda m: rates[m])
    best = min(rates, key=lambda m: rates[m])
    print(f"\n最好 = {labels[best]}（{rates[best]:.3f}），"
          f"最差 = {labels[worst]}（{rates[worst]:.3f}）")
    pair = {}
    for m in models:
        if m in (best, worst):
            continue
        b = sum(1 for i in common if vecs[m][i] == 1 and vecs[worst][i] == 0)
        c = sum(1 for i in common if vecs[m][i] == 0 and vecs[worst][i] == 1)
        p, eff = mcnemar_exact(b, c)
        pair[f"{labels[m]}_vs_{labels[worst]}"] = {
            "b": b, "c": c, "p_value": round(p, 5),
            "effect": round(eff, 4),
        }
        print(f"  {labels[m]:24s} vs {labels[worst]:20s} "
              f"b={b:3d} c={c:3d} p={p:.5f} 效应量={eff:+.3f}")
    # 最好 vs 最差
    b = sum(1 for i in common if vecs[best][i] == 1 and vecs[worst][i] == 0)
    c = sum(1 for i in common if vecs[best][i] == 0 and vecs[worst][i] == 1)
    p, eff = mcnemar_exact(b, c)
    pair[f"{labels[best]}_vs_{labels[worst]}"] = {
        "b": b, "c": c, "p_value": round(p, 5), "effect": round(eff, 4)}
    print(f"  {labels[best]:24s} vs {labels[worst]:20s} "
          f"b={b:3d} c={c:3d} p={p:.5f} 效应量={eff:+.3f}")

    res = {
        "n_common_items": len(common),
        "n_models": len(models),
        "cochran_q": round(q, 4), "cochran_df": len(models) - 1,
        "cochran_p": round(pq, 6),
        "halluc_rate_on_common": {labels[m]: round(rates[m], 4) for m in models},
        "best": labels[best], "best_rate": round(rates[best], 4),
        "worst": labels[worst], "worst_rate": round(rates[worst], 4),
        "mcnemar": pair,
    }

    # ---------- 网关层：在公共题集上做同样的检验 ----------
    gw_res = {}
    gm = sorted(gvecs)
    if len(gm) >= 2:
        gcommon = set(gvecs[gm[0]])
        for m in gm[1:]:
            gcommon &= set(gvecs[m])
        print(f"\n=== 网关层公共题集（R01-R09，{len(gm)} 个配置）===")
        print(f"  共同覆盖 {len(gcommon)} 个题-策略配对")
        groups = [[gvecs[m][i] for i in sorted(gcommon)] for m in gm]
        gq, gpq = cochran_q(groups)
        print(f"  Cochran's Q = {gq:.3f}, df = {len(gm) - 1}, p = {gpq:.5f}")
        grates = {m: sum(gvecs[m][i] for i in gcommon) / len(gcommon)
                  for m in gm}
        gworst = max(grates, key=lambda m: grates[m])
        gbest = min(grates, key=lambda m: grates[m])
        print(f"  最好 = {labels[gbest]}（{grates[gbest]:.3f}），"
              f"最差 = {labels[gworst]}（{grates[gworst]:.3f}）")
        gpair = {}
        for m in gm:
            if m in (gbest, gworst):
                continue
            b = sum(1 for i in gcommon
                     if gvecs[m][i] == 1 and gvecs[gworst][i] == 0)
            c = sum(1 for i in gcommon
                    if gvecs[m][i] == 0 and gvecs[gworst][i] == 1)
            p, eff = mcnemar_exact(b, c)
            gpair[f"{labels[m]}_vs_{labels[gworst]}"] = {
                "b": b, "c": c, "p_value": round(p, 5),
                "effect": round(eff, 4)}
            print(f"  {labels[m]:24s} vs {labels[gworst]:20s} "
                  f"b={b:3d} c={c:3d} p={p:.5f}")
        b = sum(1 for i in gcommon
                 if gvecs[gbest][i] == 1 and gvecs[gworst][i] == 0)
        c = sum(1 for i in gcommon
                if gvecs[gbest][i] == 0 and gvecs[gworst][i] == 1)
        p, eff = mcnemar_exact(b, c)
        gpair[f"{labels[gbest]}_vs_{labels[gworst]}"] = {
            "b": b, "c": c, "p_value": round(p, 5), "effect": round(eff, 4)}
        gw_res = {
            "tasks": g_sel.get("tasks"),
            "n_configs": len(gm),
            "n_items": len(gcommon),
            "cochran_q": round(gq, 4), "cochran_df": len(gm) - 1,
            "cochran_p": round(gpq, 6),
            "rates": {labels[m]: round(grates[m], 4) for m in gm},
            "best": labels[gbest], "best_rate": round(grates[gbest], 4),
            "worst": labels[gworst], "worst_rate": round(grates[gworst], 4),
            "mcnemar": gpair,
        }
    res["gateway"] = gw_res
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    main()
