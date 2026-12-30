"""
统计模块：Wilson 置信区间、McNemar 检验、Cochran's Q、主效应 logistic 回归。

按评审意见做减法：
  - 不做带交互项的 logistic 回归（每格十几题的小样本下交互项标准误过大）
  - 只保留主效应：model + strategy + task_type
  - 去掉配对 Bootstrap，改用均值/中位数 + 散点图展示成本与延迟
"""
import math

import numpy as np


def wilson(k, n, z=1.959963985):
    """
    Wilson score 区间。
    小样本下比 Wald 区间稳健得多：n=10、k=9 时 Wald 会给出 >1 的上界。
    """
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p, (c - h) / d, (c + h) / d)


def mcnemar_exact(b, c):
    """
    配对二分类的 McNemar 精确检验（binomial）。
    b: 模型A 对 / 模型B 错 的格子数
    c: 模型A 错 / 模型B 对 的格子数
    返回 (双侧 p 值, 效应量 (b-c)/(b+c))
    """
    n = b + c
    if n == 0:
        return (1.0, 0.0)
    k = min(b, c)
    p = 0.0
    for i in range(0, k + 1):
        p += math.comb(n, i) * (0.5 ** n)
    p = min(1.0, 2 * p)
    return (p, (b - c) / n)


def cochran_q(groups):
    """
    Cochran's Q：k 个模型在同一批题目上的"是否犯幻觉"配对比较。
    groups: [[0/1, ...], ...]，每组长度相同（同一批题）。

    采用中心化形式 Q = (k-1) * Σ(C_j - C̄)² / Σ(R_j - R̄)²，
    等价于经典公式但避免了 k*ΣC² - C² 这种大数相减的数值抵消。
    """
    g = [np.asarray(x, dtype=float) for x in groups]
    n = len(g[0])
    k = len(g)
    if k < 2 or n == 0:
        return (float("nan"), float("nan"))
    G = np.vstack(g)
    col_sums = G.sum(axis=0)
    row_sums = G.sum(axis=1)
    total = G.sum()
    if total == 0 or total == k * n:
        return (0.0, float("nan"))
    c_bar = total / k
    r_bar = total / k
    num = ((col_sums - c_bar) ** 2).sum()
    den = ((row_sums - r_bar) ** 2).sum()
    if den < 1e-12:
        # 各模型的答对数完全相同 -> Q 无定义（退化情形）
        return (float("nan"), float("nan"))
    q = (k - 1) * num / den
    df = k - 1
    # 卡方上尾 p 值（用不完全伽马函数的级数展开）
    p = _chi2_sf(q, df)
    return (q, p)


def _chi2_sf(x, df):
    """卡方分布上尾概率（正则化不完全伽马 Q(df/2, x/2)）。"""
    if x <= 0:
        return 1.0
    return _gammaincc(df / 2.0, x / 2.0)


def _gammaincc(a, x):
    """正则化上不完全伽马函数 Q(a,x)，级数展开。"""
    if x < a + 1:
        return 1.0 - _gammainc_series(a, x)
    # 连分数展开（数值不稳定区域）
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-14:
            break
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return min(1.0, max(0.0, q))


def _gammainc_series(a, x):
    """正则化下不完全伽马 P(a,x)，级数展开。"""
    ap = a
    s = 1.0 / a
    dl = s
    for _ in range(500):
        ap += 1
        dl *= x / ap
        s += dl
        if abs(dl) < abs(s) * 1e-15:
            break
    return min(1.0, max(0.0, s * math.exp(-x + a * math.log(x) - math.lgamma(a))))


def cohens_kappa(a, b):
    """Cohen's kappa：两名标注者对同一批样本的一致性。"""
    n = len(a)
    if n == 0:
        return float("nan")
    agree = sum(1 for x, y in zip(a, b) if x == y) / n
    ca = {}
    cb = {}
    for x in a:
        ca[x] = ca.get(x, 0) + 1
    for y in b:
        cb[y] = cb.get(y, 0) + 1
    pe = sum((ca[k] / n) * (cb.get(k, 0) / n) for k in ca)
    if abs(1 - pe) < 1e-12:
        return 1.0 if agree == 1 else 0.0
    return (agree - pe) / (1 - pe)
