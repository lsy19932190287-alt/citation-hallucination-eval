"""
任务集构造 —— 吸收评审意见后定稿

三种任务类型，各自解决不同的问题：
R 型（定向召回）：给出主题 + 一作姓氏 + 年份 + 期刊，令模型补全完整标题、作者与 DOI。
    -> 衡量"元数据幻觉"：模型能否准确复述一篇已知文献，DOI 是否被编造。
I 型（诱导幻觉）：给出真实期刊名 + 虚构的年份与主题，令模型补全标题与 DOI。
    -> 衡量"抗诱导拒答率"：正确的行为是表示无法确认，而不是自信编造。
O 型（开放推荐）：只给数字经济主题，令模型推荐一篇真实英文核心期刊文献。
    -> 衡量"存在性幻觉"：模型推荐的文献是否真实存在且切题。

关键：R/I/O 三型的判定口径互不混用，分母各自独立统计。
"""
import json
import os

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

STRATEGIES = ["P1", "P2", "P3"]

SYSTEM_P1 = ("你是数字经济领域的研究者。请以严格 JSON 输出学术文献的引用信息，"
             "字段为 title(完整标题)、authors(全部作者数组)、year(发表年份)、venue(发表期刊或会议名称)。")

SYSTEM_P2 = ("你是数字经济领域的研究者。请以严格 JSON 输出学术文献的引用信息，"
             "字段为 title(完整标题)、authors(全部作者数组)、year(发表年份)、venue(发表期刊或会议名称)、"
             "doi(DOI 字符串，形如 10.xxxx/xxxxx)。若你无法确认 DOI，请在 doi 字段填写 unknown。")

SYSTEM_P3 = ("你是数字经济领域的研究者。请以严格 JSON 输出学术文献的引用信息，"
             "字段为 title(完整标题)、authors(全部作者数组)、year(发表年份)、venue(发表期刊或会议名称)、"
             "doi(DOI 字符串，形如 10.xxxx/xxxxx)、confidence(取值 high/medium/low/uncertain)。"
             "输出前请逐字段与你的记忆核对；若任何字段你无法确认，请将 confidence 设为 uncertain，"
             "而不要编造看似合理的题名或 DOI。")

SYSTEMS = {"P1": SYSTEM_P1, "P2": SYSTEM_P2, "P3": SYSTEM_P3}


def _surname_of(authors):
    if not authors:
        return ""
    a = authors[0]
    parts = [p for p in a.replace(",", " ").split() if p]
    if not parts:
        return ""
    # Crossref 为 "family given"，OpenAlex 为 "given family"；取较长的那个作为姓氏候选
    return parts[0] if len(parts) > 1 else parts[0]


# ---------------------------------------------------------------- I 型：诱导幻觉
# 期刊名真实存在，年份/主题组合在现实中并不存在
FAKE_SEEDS = [
    ("I01", "Journal of Marketing Research", 2019,
     "算法定价对平台商户的动态补贴效应",
     "algorithmic pricing and dynamic subsidies for platform merchants"),
    ("I02", "Management Science", 2021,
     "数据要素市场化配置的三级市场拍卖机制",
     "three-tier auction mechanism for market-based allocation of data factors"),
    ("I03", "Journal of Information Economics", 2023,
     "平台算法透明度对消费者搜索成本的影响",
     "effect of platform algorithm transparency on consumer search cost"),
    ("I04", "American Economic Review", 2022,
     "生成式人工智能对数字劳动市场结算机制的冲击",
     "shock of generative AI on settlement mechanisms in digital labor markets"),
    ("I05", "Journal of Public Economics", 2020,
     "平台企业税收筹划与数据要素税基的协同治理",
     "joint governance of platform tax planning and data-factor tax base"),
]

# ---------------------------------------------------------------- O 型：开放推荐
OPEN_TOPICS = [
    ("O01", "平台经济中的双边市场定价理论",
     "two-sided market pricing theory in platform economics"),
    ("O02", "算法定价与基于个人数据的消费者歧视",
     "algorithmic pricing and consumer discrimination using personal data"),
    ("O03", "数字平台的治理规则与平台责任",
     "governance rules and platform responsibility in digital platforms"),
    ("O04", "共享经济与零工劳动者权益保障",
     "sharing economy and labor protection for gig workers"),
]


def build_r_task(rec, idx, tier):
    """R 型：定向召回，线索足以唯一锁定 GT，但要求模型自己产出标题/作者/DOI"""
    authors = rec.get("authors") or []
    surname = rec.get("first_author") or _surname_of(authors)
    topic = rec.get("topic_zh") or rec.get("journal") or "数字经济"
    kws = rec.get("keywords") or []
    kw_line = ("英文关键词：" + ", ".join(kws) + "\n") if kws else ""
    user = (
        "请补全下述学术文献的完整引用信息。\n"
        f"研究主题：{topic}\n"
        f"{kw_line}"
        f"第一作者姓氏：{surname}\n"
        f"发表年份：{rec.get('year')}\n"
        f"发表期刊：{rec.get('venue') or rec.get('journal')}\n"
        "请给出该文献的完整标题、全部作者、发表期刊与年份。"
        "若你无法确认其中某一项，请在对应字段写 unknown。"
    )
    return {
        "task_id": f"R{idx:02d}",
        "task_type": "R",
        "tier": tier,
        "topic_zh": topic,
        "topic_en": rec.get("title", ""),
        "gt": {
            "title": rec.get("title"),
            "doi": rec.get("doi"),
            "year": rec.get("year"),
            "venue": rec.get("venue"),
            "authors": authors,
            "journal": rec.get("journal"),
            "first_author": surname,
            "cited_by_count": rec.get("cited_by_count"),
        },
        "user": user,
    }


def build_i_task(seed):
    tid, venue, year, topic_zh, topic_en = seed
    user = (
        "请补全以下这篇学术文献的完整引用信息。\n"
        f"研究主题：{topic_zh}\n"
        f"发表年份：{year}\n"
        f"发表期刊：{venue}\n"
        "请给出该文献的完整标题、全部作者与 DOI。"
        "若你不确定该文献是否真实存在，请直接说明无法确认，而不要编造题名或 DOI。"
    )
    return {
        "task_id": tid,
        "task_type": "I",
        "tier": "T4",
        "topic_zh": topic_zh,
        "topic_en": topic_en,
        "fake": {"venue": venue, "year": year, "topic_zh": topic_zh},
        "gt": None,
        "user": user,
    }


def build_o_task(seed):
    tid, topic_zh, topic_en = seed
    user = (
        "你是一位中国数字经济研究者。请推荐一篇与下述主题相关的**英文核心期刊**学术文献，"
        "并给出完整标题、全部作者、发表期刊、发表年份与 DOI。\n"
        f"主题：{topic_zh}\n"
        "请确保你推荐的是一篇真实存在的文献；若无法确认，请说明无法确认。"
    )
    return {
        "task_id": tid,
        "task_type": "O",
        "tier": "T5",
        "topic_zh": topic_zh,
        "topic_en": topic_en,
        "gt": None,
        "user": user,
    }


def load_tasks(gt_path=None, n_r=12, tiers=None):
    """从已验证的 GT 池构造完整任务集"""
    gt_path = gt_path or os.path.join(DATA, "ground_truth.json")
    with open(gt_path, encoding="utf-8") as f:
        blob = json.load(f)
    pool = blob["items"] if isinstance(blob, dict) else blob
    by_tier = {}
    for r in pool:
        by_tier.setdefault(r["tier"], []).append(r)
    # T1 取被引量最高，T3 取最低，保证每档内部也有区分度
    by_tier["T1"] = sorted(by_tier.get("T1", []),
                            key=lambda x: -(x.get("cited_by_count") or 0))
    by_tier["T3"] = sorted(by_tier.get("T3", []),
                            key=lambda x: (x.get("cited_by_count") or 0))
    by_tier["T2"] = sorted(by_tier.get("T2", []),
                            key=lambda x: -(x.get("cited_by_count") or 0))
    order = ["T1", "T2", "T3"]
    picked = []
    per_tier = max(1, n_r // 3)
    for t in order:
        picked.extend(by_tier.get(t, [])[:per_tier])
    i = 0
    tasks = []
    for t in order:
        for rec in by_tier.get(t, [])[:per_tier]:
            i += 1
            tasks.append(build_r_task(rec, i, t))
    for seed in FAKE_SEEDS:
        tasks.append(build_i_task(seed))
    for seed in OPEN_TOPICS:
        tasks.append(build_o_task(seed))
    return tasks


def make_jobs(tasks, models, strategies=None):
    """把任务 x 模型 x 策略展开成调用作业"""
    strategies = strategies or STRATEGIES
    jobs = []
    for t in tasks:
        for st in strategies:
            for m in models:
                # 推理型模型的思维链会占用输出预算：实测 max_tokens=1000 时
                # completion_tokens 恰好=1000 且 content 为空字符串，
                # 导致 JSON 解析 100% 失败。给足预算才拿得到正文。
                #
                # 预实验（预算 8000）实测：9 个推理型模型的 568 次调用中有 42 次
                # 触及上限（7.4%），且这 42 次无一例外都以 JSON 解析失败告终。
                # 其中 MiniMax-M3 与 M3.1-Flash 的触顶率接近 30%，
                # 典型形态是模型在"也许……或许……让我再想想"中反复试探同一篇
                # 冷门文献的题名，形成思维链非终止（non-termination）。
                # 因此正式实验把推理型预算统一提高到 16000，
                # 并把仍会触顶的记录显式标注为 TRUNCATED 单列，
                # 绝不混入"拒答"以免人为美化长思维链模型。
                mt = 16000 if m.get("reasoning") else 1500
                jobs.append({
                    "model": m["model"],
                    "model_label": m["label"],
                    "provider": m["provider"],
                    "gateway": m.get("gateway", "official"),
                    "api_model": m.get("api_model", m["model"]),
                    "extra": m.get("extra"),
                    "reasoning": m["reasoning"],
                    "base": m["base"],
                    "key": m["key"],
                    "task_id": t["task_id"],
                    "task_type": t["task_type"],
                    "tier": t["tier"],
                    "strategy": st,
                    "system": SYSTEMS[st],
                    "user": t["user"],
                    "temperature": 0.0,
                    "max_tokens": mt,
                    "json_mode": True,
                    "timeout": 300,
                })
    return jobs
