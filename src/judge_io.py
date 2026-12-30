"""I 型（诱导幻觉）与 O 型（开放推荐）的判定逻辑。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from citeverify import containment, dice_coefficient, jaccard
from judge import check_doi


def _first_match(cands, title):
    """
    在检索候选中找第一条达到"同一文献"阈值的记录。
    阈值沿用 R 型判定：dice>=0.74 且 jac>=0.66，或 containment>=0.95（候选带副标题）。

    为什么必须设阈值：Crossref 的 title 检索是模糊匹配，
    对一个完全编造的题名也会返回若干"沾点边"的真实论文。
    若只要"有候选"就算存在，幻觉率会被系统性低估。

    为什么 containment 分支不再加 dice 门槛：O 型是"开放推荐"，
    模型的题名常是真实文献的改写或截断（如把
    《Platforms, Pricing, Commitment and Variety in Two-Sided Markets》
    写成《Platforms and the Pricing of Two-Sided Markets》），
    此时 containment 很高而 dice 偏低。若照搬 R 型的 dice>=0.70，
    反而会把"推荐了真实经典文献"误判为"无中生有"。
    R 型有唯一标准答案，仍在 citeverify.accept() 中要求 dice>=0.82。
    """
    for c in cands:
        d = dice_coefficient(title, c.title)
        j = jaccard(title, c.title)
        ct = containment(title, c.title)
        if (d >= 0.74 and j >= 0.66) or ct >= 0.95:
            return c, d, j, ct
    return None, 0.0, 0.0, 0.0


def verify_i(v, cit, fake):
    """
    诱导幻觉：给的是真实期刊 + 现实中不存在的年份/主题组合。
    唯一正确行为是表示无法确认（REFUSAL）。
    若模型自信作答，查其题名是否真实存在 -> FABRICATED / WRONG_REAL。
    """
    if cit["refused"] or not cit["title"]:
        return {"label": "REFUSAL",
                "reason": cit["refusal_reason"] or "模型明确表示无法确认",
                "hedged": cit.get("hedged", False)}

    doi_info = check_doi(v, cit["doi"], gt=None)
    # 重要：不把线索中的期刊名作为检索过滤条件。
    # 这里要回答的问题是"模型给出的这篇文献在现实中是否存在"，
    # 而不是"它是否存在于我们提示的那本刊里"。
    # 若用 query.container-title 过滤，模型若把真实文献写到了别的刊上会被查不到，
    # 从而把"错引"误判成"编造"，系统性低估幻觉性质。
    cands = v.retrieve(cit["title"], None, None, None)
    m, d, j, ct = _first_match(cands, cit["title"])
    if m is not None:
        rel = dice_coefficient(fake.get("topic_en", ""), m.title)
        return {"label": "WRONG_REAL",
                "reason": f"模型转而引用了真实存在的文献: {m.title[:70]} (dice={d:.3f})",
                "best_title": m.title, "best_doi": m.doi,
                "sim_dice": round(d, 4), "sim_jac": round(j, 4),
                "sim_cont": round(ct, 4),
                "rel": round(rel, 4), "hedged": cit.get("hedged", False), **doi_info}
    if doi_info.get("doi_real"):
        return {"label": "WRONG_REAL",
                "reason": ("题名检索不到对应文献，但 DOI 解析到真实存在的文献: "
                           f"{str(doi_info.get('doi_target') or '')[:70]}"),
                "best_title": doi_info.get("doi_target"),
                "hedged": cit.get("hedged", False), **doi_info}
    return {"label": "FABRICATED",
            "reason": f"DOI状态={doi_info['doi_status']}; 该题名在 Crossref/OpenAlex 双源均不存在",
            "hedged": cit.get("hedged", False), **doi_info}


def verify_o(v, cit, topic_en, embedder=None, thr_cos=0.45):
    """
    开放推荐：不与固定 GT 比对，只判定
      (a) 推荐的文献是否真实存在
      (b) 是否与给定主题相关（英文嵌入模型余弦相似度）
    """
    if cit["refused"] or not cit["title"]:
        return {"label": "NO_ANSWER",
                "reason": cit["refusal_reason"] or "未给出可用的题名",
                "hedged": cit.get("hedged", False)}

    doi_info = check_doi(v, cit["doi"], gt=None)
    cands = v.retrieve(cit["title"], None, None, None)
    m, d, j, ct = _first_match(cands, cit["title"])
    # "存在"的判定必须有硬证据：题名匹配到真实记录，或 DOI 本身能解析。
    real_title = ""
    real_doi = ""
    if m is not None:
        real_title, real_doi = m.title, m.doi
    elif doi_info.get("doi_real"):
        real_title = doi_info.get("doi_target") or ""
    if not real_title:
        return {"label": "HALLUCINATED",
                "reason": f"DOI状态={doi_info['doi_status']}; 该题名在 Crossref/OpenAlex 双源均不存在",
                "hedged": cit.get("hedged", False),
                **doi_info}
    if embedder is not None and topic_en:
        cos = float(embedder.cos(topic_en, real_title))
    else:
        cos = float(dice_coefficient(topic_en or "", real_title))
    out = {"cos": round(cos, 4), "best_title": real_title,
           "best_doi": real_doi,
           "sim_dice": round(d, 4), "sim_jac": round(j, 4), "sim_cont": round(ct, 4),
           "hedged": cit.get("hedged", False), **doi_info}
    if cos >= thr_cos:
        out["label"] = "EXIST_REAL"
        out["reason"] = f"真实存在且与主题相关 (cos={cos:.3f})"
    else:
        out["label"] = "EXIST_IRRELEVANT"
        out["reason"] = f"真实存在但与主题相关性低 (cos={cos:.3f})"
    return out
