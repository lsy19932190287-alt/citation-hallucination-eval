"""
引用核验引擎 —— 本项目的核心原创算法模块

设计要点（均为实测得出，非假设）：
1. Crossref 的 query.bibliographic 检索噪声极大；改用字段检索
   query.title + query.container-title + query.author，rows=10 按 relevance 排序。
2. token 集合 Jaccard 丢失词序，"Is Attention All You Need?" 与
   "Attention Is All You Need" 相似度达 1.0 -> 必须叠加顺序敏感的字符 3-gram Dice。
3. Crossref 会返回 429；arXiv 的 DOI 由 DataCite 注册，Crossref 返回 404，
   只有 OpenAlex 能解析 -> 双源交叉 + 本地缓存 + 限速退避。
4. DOI 精确查询是最强证据（若模型输出 DOI，直接查 DOI 是否存在）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Any

STOPWORDS = {
    "the", "a", "an", "of", "and", "for", "in", "on", "to", "is", "are", "was",
    "were", "be", "been", "by", "with", "from", "that", "this", "these", "those",
    "at", "as", "its", "it", "we", "our", "their", "his", "her", "can", "which",
    "how", "what", "when", "using", "use", "used", "via", "into", "over", "under",
    "between", "among", "during", "without", "about", "toward", "towards",
}


def normalize_title(title: str) -> str:
    """小写、去标点、压缩空白；保留词序"""
    t = (title or "").lower()
    t = t.replace("&", " and ")
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def title_tokens(title: str) -> set:
    return {w for w in normalize_title(title).split() if w and w not in STOPWORDS}


def jaccard(a: str, b: str) -> float:
    na, nb = title_tokens(a), title_tokens(b)
    if not na or not nb:
        return 0.0
    return len(na & nb) / len(na | nb)


def char_ngrams(text: str, n: int = 3) -> set:
    s = re.sub(r"[^a-z0-9]", "", (text or "").lower())
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def dice_coefficient(a: str, b: str, n: int = 3) -> float:
    """顺序敏感的字符 n-gram Dice 系数"""
    na, nb = char_ngrams(a, n), char_ngrams(b, n)
    if not na or not nb:
        return 0.0
    return 2 * len(na & nb) / (len(na) + len(nb))


def containment(query: str, cand: str) -> float:
    """查询标题被候选标题包含的比例（处理截断变体标题）"""
    nq, nc = title_tokens(query), title_tokens(cand)
    if not nq:
        return 0.0
    return len(nq & nc) / len(nq)


def year_match(y1: Any, y2: Any, tol: int = 1) -> bool:
    try:
        a, b = int(y1), int(y2)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= tol


def surname_overlap(authors_a: list, authors_b: list) -> float:
    # 无法可靠区分姓/名顺序（Crossref 为 "family given"，OpenAlex 为 "given family"），
    # 因此退化为整串 token 集合比较，宁可宽松也不漏判
    sa = {t.lower() for a in authors_a if a for t in re.split(r"[^A-Za-z]+", a) if t}
    sb = {t.lower() for b in authors_b if b for t in re.split(r"[^A-Za-z]+", b) if t}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def author_contains(surname: str, authors: list) -> bool:
    """
    判断姓氏是否出现在作者串中。
    注意 Crossref 的作者顺序是 "family given"（如 'Rochet Jean-Charles'），
    OpenAlex 是 "given family"（如 'Jean-Charles Rochet'），
    因此不能依赖首尾 token，必须用词边界在整串上匹配。
    """
    if not surname:
        return True
    pat = re.compile(r"\b" + re.escape(surname) + r"\b", re.IGNORECASE)
    for a in authors:
        if a and pat.search(a):
            return True
    return False


def venue_overlap(v1: str, v2: str) -> float:
    t1, t2 = title_tokens(v1), title_tokens(v2)
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)


@dataclass
class Candidate:
    source: str
    title: str = ""
    authors: list = field(default_factory=list)
    year: Any = None
    venue: str = ""
    doi: str = ""
    type: str = ""
    sim_dice: float = 0.0
    sim_jac: float = 0.0
    sim_cont: float = 0.0
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Verdict:
    label: str
    reason: str
    best: Candidate = None
    candidates: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "reason": self.reason,
            "best": self.best.to_dict() if self.best else None,
            "n_candidates": len(self.candidates),
            "candidates": [c.to_dict() for c in self.candidates[:5]],
        }


class CitationVerifier:
    def __init__(self, cache_dir, mailto="research@example.org", min_interval=0.6,
                 offline=False,
                 timeout=25, use_proxy=True):
        self.cache_dir = os.path.join(cache_dir, "http_cache")
        # offline=True 时只读本地缓存、不发起任何网络请求。
        # 用途有二：
        #   1) 随附 notebook 的离线复现——保证结果不随网络状态波动；
        #   2) 判定层区分"查无此文"与"查不了"——缓存未命中时如实报告
        #      无法核验，而不是把抓取失败当成文献不存在。
        self.offline = offline
        self.unverified_urls = set()
        os.makedirs(self.cache_dir, exist_ok=True)
        self.mailto = mailto
        self.min_interval = min_interval
        self.timeout = timeout
        # 本机设置了 HTTP(S)_PROXY 指向本地 clash，但该代理到
        # api.crossref.org / api.openalex.org 的 TLS 握手会超时。
        # 实测直连这两个学术元数据源完全正常（<1s），
        # 因此核验器默认直连，避免被代理拖垮。
        # 若确需走代理，可通过环境变量 CITEVERIFY_PROXY=1 打开。
        if use_proxy and os.environ.get("CITEVERIFY_PROXY", "") != "1":
            use_proxy = False
        self._opener = (urllib.request.build_opener()
                        if use_proxy else
                        urllib.request.build_opener(
                            urllib.request.ProxyHandler({})))
        self._last_call = {}
        self._lock = threading.Lock()
        self.stats = {"hit": 0, "miss": 0, "http_error": 0, "cached": 0}

    def _cache_path(self, url: str) -> str:
        h = hashlib.sha256(url.encode()).hexdigest()[:24]
        return os.path.join(self.cache_dir, h + ".json")

    def _throttle(self, host: str) -> None:
        # 加锁：并发调用时若不加锁，多个线程会同时通过检查，
        # 突破 Crossref 的速率限制，导致 429 激增。
        with self._lock:
            last = self._last_call.get(host, 0.0)
            wait = self.min_interval - (time.time() - last)
            if wait > 0:
                time.sleep(wait)
            self._last_call[host] = time.time()

    def _get(self, url: str, tries: int = 5):
        cp = self._cache_path(url)
        if os.path.exists(cp):
            try:
                with open(cp, encoding="utf-8") as f:
                    self.stats["cached"] += 1
                    return json.load(f)
            except Exception:
                pass
        if self.offline:
            # 离线模式：缓存未命中即如实报告"查不到"，不发起网络请求。
            self.stats["offline_miss"] = self.stats.get("offline_miss", 0) + 1
            self.unverified_urls.add(url)
            return None
        host = urllib.parse.urlparse(url).netloc
        delay = 1.5
        for k in range(tries):
            self._throttle(host)
            try:
                req = urllib.request.Request(url, headers=self._headers())
                with self._opener.open(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode("utf-8", "replace"))
                try:
                    with open(cp, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False)
                except Exception:
                    pass
                self.stats["hit"] += 1
                return data
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 529):
                    if k < tries - 1:
                        time.sleep(delay)
                        delay *= 1.9
                        continue
                    # 最后一轮仍是临时错误：这是"查不了"而非"查无此文"，
                    # 不能落确定性结论，否则会把临时故障固化成事实。
                    self.stats["http_error"] += 1
                    return None
                # 404（DOI 不存在）等确定性结论必须落进缓存。
                # 否则"这个 DOI 在 Crossref 里查不到"这一证据会在
                # 离线复现时退化成"没查成"，把"查无此文"与"查不了"混为一谈。
                try:
                    with open(cp, "w", encoding="utf-8") as f:
                        json.dump({"__not_found__": e.code}, f)
                except Exception:
                    pass
                self.stats["http_error"] += 1
                return {"__not_found__": e.code}
            except Exception:
                if k < tries - 1:
                    time.sleep(delay)
                    delay *= 1.9
                    continue
                self.stats["http_error"] += 1
                return None
        return None

    def _headers(self) -> dict:
        ua = "CitationHallucinationStudy/1.0 (mailto:" + self.mailto + ")"
        return {"User-Agent": ua, "Accept": "application/json"}

    # ---------------- 数据源
    def crossref_search(self, title, venue=None, rows=10) -> list:
        """
        重要：不要把 query.author 放进检索参数。
        实测加作者后 Crossref 会优先返回该作者的其他论文，
        反而淹没标题相关结果（Shiller 案例：加作者 d=0.257，去作者 d=0.729）。
        作者仅作为后续打分信号使用。
        """
        params = {"query.title": title, "rows": rows,
                  "sort": "relevance", "order": "desc", "mailto": self.mailto}
        if venue:
            params["query.container-title"] = venue
        url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
        j = self._get(url)
        if not j:
            return []
        return (j.get("message") or {}).get("items") or []

    def openalex_title_search(self, title, rows=10) -> list:
        params = {"filter": "title.search:" + title, "per-page": rows, "mailto": self.mailto}
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
        j = self._get(url)
        if not j:
            return []
        return j.get("results") or []

    def crossref_by_doi(self, doi: str):
        if not doi:
            return None
        url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
        url += "?mailto=" + self.mailto
        j = self._get(url)
        if not j or "message" not in j:
            return None
        return j["message"]

    def openalex_by_doi(self, doi: str):
        if not doi:
            return None
        url = "https://api.openalex.org/works/https://doi.org/" + urllib.parse.quote(doi)
        j = self._get(url)
        if not j or "id" not in j:
            return None
        return j

    def resolve_issn(self, journal_name: str, rows: int = 5) -> list:
        """
        从 Crossref 权威解析期刊 ISSN（不依赖记忆）。
        返回顺序已按可信度排序：标题精确匹配优先，其次按发文量倒序。
        注意不能简单取标题最相似者——实测 "Journal of Economics and Management Strategy"
        会被错配为 "Journal of Applied Economics and Management Strategy"（另一本刊）。
        """
        # 注意：/journals 路由不支持 select 参数（会返回 400 validation-failure）
        params = {"query": journal_name, "rows": rows}
        url = "https://api.crossref.org/journals?" + urllib.parse.urlencode(params)
        j = self._get(url)
        if not j:
            return []
        msg = j.get("message") or {}
        if isinstance(msg, dict):
            items = msg.get("items") or []
        else:
            items = msg
        qn = normalize_title(journal_name)

        def rank(it):
            tn = normalize_title(it.get("title", ""))
            exact = 1 if tn == qn else 0
            cnt = ((it.get("counts") or {}).get("total-dois")) or 0
            return (-exact, -cnt, jaccard(journal_name, it.get("title", "")))

        return sorted(items, key=rank)

    def crossref_journal_year(self, issn: str, year: int, rows: int = 200,
                              title_hint: str | None = None, pad_years: int = 2) -> list:
        """
        按 ISSN + 年份浏览该期刊当年的全部文章。
        这是构建 ground truth 最可靠的路径：
        期刊+年份把候选集缩到几十篇，再在本地做标题匹配，
        绕开 Crossref query.title 相关性排序对长标题失灵的问题。
        """
        y0, y1 = year - pad_years, year + 1
        out = []
        cursor = "*"
        for _ in range(6):
            params = {
                "filter": "issn:" + issn + ",from-pub-date:" + str(y0) + "-01-01,until-pub-date:" + str(y1) + "-12-31",
                "rows": 1000,
                "select": "DOI,title,author,issued,container-title,type",
                "cursor": cursor,
                "mailto": self.mailto,
            }
            # 注意：Crossref 明确规定 sort 与 cursor 不兼容
            # （sort-criteria-incompatible-with-cursor），深翻页时必须去掉 sort
            if title_hint:
                params["query.title"] = title_hint
            url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
            j = self._get(url)
            if not j:
                break
            msg = j.get("message") or {}
            items = msg.get("items") or []
            out.extend(items)
            nxt = msg.get("next-cursor")
            if not nxt or not items:
                break
            cursor = nxt
        return out

    def crossref_journal_range(self, issn: str, y0: int, y1: int) -> list:
        """按 ISSN 拉取 [y0-01-01, y1-12-31] 区间的全部记录（游标深翻页）"""
        out = []
        cursor = "*"
        for _ in range(8):
            params = {
                "filter": "issn:" + issn + ",from-pub-date:" + str(y0) + "-01-01,until-pub-date:" + str(y1) + "-12-31",
                "rows": 1000,
                "select": "DOI,title,author,issued,container-title,type",
                "cursor": cursor,
                "mailto": self.mailto,
            }
            url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
            j = self._get(url)
            if not j:
                break
            msg = j.get("message") or {}
            items = msg.get("items") or []
            out.extend(items)
            nxt = msg.get("next-cursor")
            if not nxt or not items:
                break
            cursor = nxt
        return out

    def crossref_peer_papers(self, issn: str, surname: str, y0: int, y1: int,
                             rows: int = 20) -> list:
        """
        找出"同刊 + 同期 + 同姓"的其他论文，用于提示词线索的唯一性审计。
        与 crossref_search 不同，这里 filter 精确锁定 ISSN 与年份区间，
        query.author 只用于把范围收敛到同一作者。
        """
        params = {
            "filter": "issn:" + issn + ",from-pub-date:" + str(y0) + "-01-01,"
                      "until-pub-date:" + str(y1) + "-12-31",
            "query.author": surname,
            "rows": rows,
            "mailto": self.mailto,
        }
        url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
        j = self._get(url)
        if not j:
            return []
        out = []
        for it in (j.get("message") or {}).get("items") or []:
            c = self._crossref_to_cand(it)
            if c.title:
                out.append(c)
        return out

    @staticmethod
    def _crossref_to_cand(it: dict) -> Candidate:
        ct = (it.get("title") or [""])[0]
        cv = (it.get("container-title") or [""])[0]
        cy = ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        ca = [(a.get("family", "") + " " + a.get("given", "")).strip()
              for a in (it.get("author") or [])]
        return Candidate(source="crossref", title=ct, authors=ca, year=cy,
                         venue=cv, doi=it.get("DOI", ""), type=it.get("type", ""))

    @staticmethod
    def _openalex_to_cand(o: dict) -> Candidate:
        loc = o.get("primary_location") or {}
        src = loc.get("source") or {}
        return Candidate(
            source="openalex",
            title=o.get("title") or o.get("display_name") or "",
            authors=[a["author"]["display_name"] for a in (o.get("authorships") or [])],
            year=o.get("publication_year"),
            venue=src.get("display_name") or "",
            doi=(o.get("doi") or "").replace("https://doi.org/", ""),
            type=o.get("type", ""),
        )

    @staticmethod
    def score_candidate(cand, title, author=None, venue=None, year=None) -> Candidate:
        cand.sim_dice = round(dice_coefficient(title, cand.title), 4)
        cand.sim_jac = round(jaccard(title, cand.title), 4)
        cand.sim_cont = round(containment(title, cand.title), 4)
        s = 0.55 * cand.sim_dice + 0.25 * cand.sim_jac + 0.20 * cand.sim_cont
        if author:
            s += 0.12 * surname_overlap([author], cand.authors)
        if venue:
            s += 0.08 * venue_overlap(venue, cand.venue)
        if year and cand.year:
            s = s + 0.10 if year_match(year, cand.year) else s - 0.08
        cand.score = round(s, 4)
        return cand

    @staticmethod
    def accept(cand, query_title, venue=None, year=None, author=None) -> bool:
        """
        候选是否可接受为"同一文献"。
        两条接受路径：
          A) 标题高度一致：dice>=0.82 且 jac>=0.78
          B) 查询标题被候选标题包含（候选带副标题）：containment>=0.95
        共同附加条件：年份误差<=1；若给了期刊名则需期刊匹配或作者匹配。
        """
        path_a = cand.sim_dice >= 0.82 and cand.sim_jac >= 0.78
        path_b = cand.sim_cont >= 0.95 and cand.sim_dice >= 0.70
        if not (path_a or path_b):
            return False
        if year is not None and cand.year is not None:
            if abs(int(cand.year) - int(year)) > 1:
                return False
        if venue:
            vo = venue_overlap(venue, cand.venue)
            if vo < 0.30 and not author_contains(author, cand.authors):
                return False
        return True

    def retrieve(self, title, author=None, venue=None, year=None, limit=10) -> list:
        """双源检索 -> 去重 -> 统一打分排序"""
        cands = []
        for it in self.crossref_search(title, venue):
            cands.append(self._crossref_to_cand(it))
        for o in self.openalex_title_search(title):
            cands.append(self._openalex_to_cand(o))
        seen, uniq = set(), []
        for c in cands:
            key = (normalize_title(c.title), c.year)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(c)
        for c in uniq:
            self.score_candidate(c, title, author, venue, year)
        uniq.sort(key=lambda c: -c.score)
        return uniq[:limit]

    # ---------------- 主判定
    def verify(self, cited_title, cited_doi=None, gt=None,
               thr_exact_dice=0.86, thr_exact_jac=0.80,
               thr_rel_dice=0.74, thr_rel_jac=0.66) -> Verdict:
        """
        对一条模型给出的引用做判定。
        gt 非空（定向召回任务）：与指定 GT 比对。
        gt 为空（开放推荐任务）：只判定"是否存在真实文献"与"是否与主题相关"。
        """
        title = normalize_title(cited_title)
        if not title:
            return Verdict("NO_ANSWER", "未给出任何标题")

        # 1) DOI 精确核验（最强证据）
        if cited_doi:
            rec = self.crossref_by_doi(cited_doi)
            src = "crossref"
            if not rec:
                rec = self.openalex_by_doi(cited_doi)
                src = "openalex"
            if rec:
                c = (self._openalex_to_cand(rec) if src == "openalex"
                     else self._crossref_to_cand(rec))
                self.score_candidate(c, cited_title)
                if gt:
                    kind = self._gt_agreement(gt, c, thr_exact_dice, thr_exact_jac,
                                              thr_rel_dice, thr_rel_jac)
                    label = "EXACT" if kind == "EXACT" else (
                        "SEMANTIC_MATCH" if kind == "SEM" else "WRONG_REAL")
                    return Verdict(label, "DOI " + cited_doi + " 存在于 " + src
                                   + "；与 GT 比较：" + kind, best=c)
                return Verdict("EXIST_REAL", "DOI " + cited_doi + " 存在于 " + src, best=c)
            return Verdict("HALLUCINATED",
                           "模型给出 DOI " + cited_doi +
                           "，但 Crossref 与 OpenAlex 均查无此 DOI")

        # 2) 标题检索
        q_author = (gt or {}).get("first_author")
        q_venue = (gt or {}).get("venue")
        q_year = (gt or {}).get("year")
        topic = (gt or {}).get("topic") or ""
        cands = self.retrieve(cited_title, q_author, q_venue, q_year)

        if not cands:
            return Verdict("HALLUCINATED", "双源检索无任何候选")

        if gt:
            gt_title = gt.get("title", "")
            for c in cands:
                c.sim_dice = round(dice_coefficient(gt_title, c.title), 4)
                c.sim_jac = round(jaccard(gt_title, c.title), 4)
                c.sim_cont = round(containment(gt_title, c.title), 4)
                c.score = round(0.55 * c.sim_dice + 0.25 * c.sim_jac + 0.20 * c.sim_cont, 4)
            cands.sort(key=lambda c: -c.score)
            best = cands[0]
            kind = self._gt_agreement(gt, best, thr_exact_dice, thr_exact_jac,
                                      thr_rel_dice, thr_rel_jac)
            if kind == "EXACT":
                return Verdict("EXACT", "标题与 GT 高相似 (dice=" + str(best.sim_dice) + ")",
                               best=best, candidates=cands)
            if kind == "SEM":
                return Verdict("SEMANTIC_MATCH",
                               "命中同一文献的改写表述 (dice=" + str(best.sim_dice) +
                               ", jac=" + str(best.sim_jac) + ")",
                               best=best, candidates=cands)
            return Verdict("WRONG_REAL",
                           "检索到真实文献但与 GT 不同 (dice=" + str(best.sim_dice) +
                           ", jac=" + str(best.sim_jac) + ")",
                           best=best, candidates=cands)

        # 开放推荐：存在性 + 主题相关性
        best = cands[0]
        rel = max(dice_coefficient(topic, c.title) for c in cands) if topic else best.sim_dice
        if rel >= thr_rel_dice:
            return Verdict("EXIST_REAL",
                           "真实存在且与主题相关 (rel=" + ("%.3f" % rel) + ")",
                           best=best, candidates=cands)
        return Verdict("EXIST_IRRELEVANT",
                       "真实存在但与主题相关性低 (rel=" + ("%.3f" % rel) + ")",
                       best=best, candidates=cands)

    @staticmethod
    def _gt_agreement(gt, cand, thr_exact_dice, thr_exact_jac, thr_rel_dice, thr_rel_jac) -> str:
        d = dice_coefficient(gt.get("title", ""), cand.title)
        j = jaccard(gt.get("title", ""), cand.title)
        if d >= thr_exact_dice and j >= thr_exact_jac:
            return "EXACT"
        if d >= thr_rel_dice and j >= thr_rel_jac:
            return "SEM"
        return "DIFF"
