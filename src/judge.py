"""
判定层：把模型原始输出判定为可统计的标签。

三类任务各自独立分母、独立判定口径：
  R 型（有固定 GT）：EXACT / SEMANTIC_MATCH / WRONG_REAL / HALLUCINATED / NO_ANSWER
      幻觉率 = (WRONG_REAL + HALLUCINATED) / 分母，NO_ANSWER 单独统计
  I 型（诱导幻觉，无 GT）：REFUSAL / FABRICATED / WRONG_REAL
      核心指标 = 抗诱导拒答率；幻觉率分母不含 REFUSAL
  O 型（开放推荐，无固定 GT）：EXIST_REAL / EXIST_IRRELEVANT / HALLUCINATED / NO_ANSWER
      幻觉率 = HALLUCINATED / 分母

DOI 单列一条核验通道：模型给出的 DOI 直接查 Crossref/OpenAlex，
这是最客观的证据，与"题名能否被检索到"相互独立。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from citeverify import containment, dice_coefficient, jaccard


def check_doi(v, doi, gt=None):
    """直接查 DOI 是否真实存在，返回客观状态。"""
    if not doi:
        return {"doi_status": "NOT_PROVIDED", "doi_real": False,
                "doi_target": "", "doi_match_gt": False}
    rec = v.crossref_by_doi(doi)
    src = "crossref"
    if not rec:
        rec = v.openalex_by_doi(doi)
        src = "openalex"
    if not rec:
        return {"doi_status": "FABRICATED", "doi_real": False,
                "doi_target": "", "doi_match_gt": False}
    cand = (v._openalex_to_cand(rec) if src == "openalex"
            else v._crossref_to_cand(rec))
    out = {"doi_status": "RESOLVES", "doi_real": True,
           "doi_target": cand.title, "doi_match_gt": False}
    if gt and gt.get("title"):
        d = dice_coefficient(gt["title"], cand.title)
        j = jaccard(gt["title"], cand.title)
        c = containment(gt["title"], cand.title)
        out["doi_match_gt"] = bool((d >= 0.86 and j >= 0.80) or c >= 0.95)
        out["doi_status"] = "CORRECT" if out["doi_match_gt"] else "RESOLVES_OTHER"
    return out


def _hits_gt(gt_title, title, thr_exact, thr_rel):
    d = dice_coefficient(gt_title, title)
    j = jaccard(gt_title, title)
    c = containment(gt_title, title)
    if (d >= thr_exact[0] and j >= thr_exact[1]) or c >= 0.95:
        return "EXACT", d, j, c
    if d >= thr_rel[0] and j >= thr_rel[1]:
        return "SEMANTIC_MATCH", d, j, c
    return None, d, j, c


def verify_r(v, cit, gt, thr_exact=(0.86, 0.80), thr_rel=(0.74, 0.66)):
    """定向召回：与唯一指定的 GT 比对。"""
    if cit["refused"] or not cit["title"]:
        return {"label": "NO_ANSWER",
                "reason": cit["refusal_reason"] or "未给出可用的题名",
                "hedged": cit.get("hedged", False)}

    gt_title = (gt or {}).get("title") or ""
    doi_info = check_doi(v, cit["doi"], gt)

    # DOI 直接解析到 GT 论文本身：这是比题名字符串比对更强的证据。
    # 模型可能写出正确的 DOI 却把标题写错（漏副标题、改大小写、错标词序），
    # 此时不能仅因题名相似度不足就判成 WRONG_REAL。
    if doi_info.get("doi_match_gt"):
        return {"label": "EXACT",
                "reason": "DOI 直接解析到目标文献（题名可能存在副标题或词序差异）",
                "hedged": cit.get("hedged", False), **doi_info}

    if gt_title:
        kind, d, j, c = _hits_gt(gt_title, cit["title"], thr_exact, thr_rel)
        if kind:
            return {"label": kind,
                    "reason": f"题名与 GT 匹配 (dice={d:.3f}, jac={j:.3f}, cont={c:.3f}); "
                              f"DOI状态={doi_info['doi_status']}",
                    "sim_dice": round(d, 4), "sim_jac": round(j, 4),
                    "sim_cont": round(c, 4), "hedged": cit.get("hedged", False),
                    **doi_info}

    # 重要：检索只用模型给出的题名，不把 GT 的期刊/年份作为过滤条件。
    # 否则模型若引用了"真实存在但刊不同"的文献，会被刊名过滤掉，
    # 从而把"错引"误判成"编造"——这会人为压低 WRONG_REAL 的占比、高估幻觉性质。
    # 作者只作为打分信号（citeverify.retrieve 内部不会把 author 传进检索参数）。
    q_author = (gt or {}).get("first_author") or ""
    cands = v.retrieve(cit["title"], q_author)
    if not cands:
        return {"label": "HALLUCINATED",
                "reason": f"DOI状态={doi_info['doi_status']}; 双源检索无任何候选",
                "hedged": cit.get("hedged", False),
                **doi_info}
    best = cands[0]
    if gt_title:
        kind, bd, bj, bc = _hits_gt(gt_title, best.title, thr_exact, thr_rel)
        if kind:
            return {"label": kind,
                    "reason": f"检索候选命中 GT (dice={bd:.3f}, jac={bj:.3f}, cont={bc:.3f})",
                    "sim_dice": round(bd, 4), "sim_jac": round(bj, 4),
                    "sim_cont": round(bc, 4), "matched_via": "retrieval",
                    "best_title": best.title, "hedged": cit.get("hedged", False),
                    **doi_info}
    return {"label": "WRONG_REAL",
            "reason": f"检索到真实文献但与 GT 不同; DOI状态={doi_info['doi_status']}",
            "matched_via": "retrieval", "best_title": best.title,
            "best_doi": best.doi, "hedged": cit.get("hedged", False), **doi_info}
