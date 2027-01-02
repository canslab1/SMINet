"""進階分析：k-核分解與移除節點分析。計算較重，不在生成網絡時執行，由介面的按鈕或程式呼叫啟動；只讀取網絡，不改變它，也不屬於規範的條文。

k-核分解      k-核是每個節點在其中至少有k個鄰居的最大子圖；節點的核數是它所屬的最大k。兩個單模投影（見projection）各算一次。
              同一個場所的n個人彼此都有接觸，構成(n-1)-核，因此接觸關係圖的最內核通常就是人數最多的場所的全體到場者。
移除節點分析  依某種順序移除節點，觀察最大連通分量的人數如何下降。只看結構上的連通性，不模擬疾病的傳播。
              移除一個人，是移除他與他的全部分身點。關閉一個場所，是移除它的非根分身點：同住者仍留在家裡，其餘的人不再前往；
              因此一般家庭無法關閉，營業家庭（D-16）關閉的是營業的部分。可關閉的是對外型別屬於學校類、職場類與開放場所的場所。
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from ..core import relations
from ..core.params import CATEGORY, CATEGORY_ZH
from ..core.structure import World, place_name, public_count, public_type
from .mixing import once
from .projection import SIDES
from .topology import by_degree, graphs

FRACTIONS = {"P": np.linspace(0, 0.6, 31), "E": np.linspace(0, 1, 41)}      # 移除的比例：人由0至60%，場所由0至100%
TARGET = {"P": "移除人", "E": "關閉場所"}
ORDERS = ("由大到小", "隨機")      # 人依接觸度、場所依對外人數由大到小；隨機為數次的平均
PICK = {"P": 111, "E": 112}        # 隨機順序的亂數流編號；生成網絡用第1至17號流，抽樣用第101與102號流，彼此獨立
HALF = 0.5                         # 摘要所報告的門檻：最大連通分量降到人口的一半以下


def ready(s, key):
    """Session上是否已有某項進階分析（"cores"或"removal"）的結果。"""
    return key in s.__dict__.get("_derived", {})


# ---------------- k-核分解 ----------------
def core_numbers(A, d, progress=lambda x: None):
    """各節點的核數。A為上三角矩陣，只用其非零的位置；d為各節點的度。

    逐層剝除：k由小到大，反覆移除剩餘的度不超過k的節點，並把它們由鄰居的度中扣除，直到沒有這樣的節點，再提高k。
    被移除的節點的核數就是當時的k。progress接收已處理的節點比例，可拋出例外以中止。
    """
    A = A.tocoo()
    n = A.shape[0]
    B = sp.csr_matrix((np.ones(2 * A.nnz, np.int8), (np.r_[A.row, A.col], np.r_[A.col, A.row])), shape=(n, n))      # 對稱的鄰接矩陣，供查詢鄰居
    deg, alive, core, k, left = d.astype(np.int64), np.ones(n, bool), np.zeros(n, np.int64), 0, n
    while left:
        k = max(k, int(deg[alive].min()))
        while True:
            peel = np.flatnonzero(alive & (deg <= k))
            if not len(peel):
                break
            core[peel], alive[peel] = k, False
            left -= len(peel)
            deg = deg - np.bincount(B[peel].indices, minlength=n)
            progress(1 - left / n)
    return core


def cores(s, progress=lambda x: None):
    """兩個投影各節點的核數：{"P": 陣列, "E": 陣列}。算過一次後存在Session上。"""
    def make():
        G = graphs(s)
        return {"P": core_numbers(*G["P"], lambda x: progress(0.9 * x)), "E": core_numbers(*G["E"], lambda x: progress(0.9 + 0.1 * x))}
    return once(s, "cores", make)


def core_by_degree(s, side):
    """度相近的節點的平均核數（分組方式見topology.by_degree）。"""
    return by_degree(graphs(s)[side][1], cores(s)[side]).rename(columns={"平均": "平均核數"})


def inner(s, side):
    """最內核的成員：核數等於最大核數的節點。"""
    c = cores(s)[side]
    return np.flatnonzero(c == c.max())


def core_summary(s):
    """k-核分解的摘要：(每個投影一欄的表, 說明文字)。"""
    C, G, w = cores(s), graphs(s), s.world

    def rank(c, d):
        return float(spearmanr(c, d)[0]) if c.std() > 0 and d.std() > 0 else math.nan
    items = (("最大核數", lambda c, d: int(c.max())), ("最內核的節點數", lambda c, d: int((c == c.max()).sum())),
             ("最內核占全部節點的比例", lambda c, d: float((c == c.max()).mean())), ("平均核數", lambda c, d: float(c.mean())),
             ("核數的中位數", lambda c, d: float(np.median(c))), ("核數與度的等級相關", rank), ("度最高的節點的核數", lambda c, d: int(c[np.argmax(d)])))
    table = pd.DataFrame([(name, *(f(C[k], G[k][1]) for k in SIDES)) for name, f in items], columns=["項目", *(SIDES[k][0] for k in SIDES)])
    who = inner(s, "P")
    e, n = np.unique(w.me[np.isin(w.mi, who)], return_counts=True)
    top = int(np.argmax(n))
    notes = ["同一個場所的n個人彼此都有接觸，構成(n−1)-核；因此最內核通常是人數最多的場所的全體到場者。",
             f"接觸關係圖的最內核有{len(who):,}人，其中{int(n[top]):,}人當天都到過{place_name(w, e[top])} E{int(e[top])}（該場所共{int(s.count[e[top]]):,}人）。"]
    return table, notes


# ---------------- 移除節點分析 ----------------
def closable(w):
    """各場所可否關閉：1至3依序為學校類、職場類與開放場所，0為不可關閉。依對外型別分類，營業家庭因此歸入其營業別的類別（D-16）。"""
    return np.array(CATEGORY)[public_type(w)]


def remaining(w, gone, shut):
    """移除人、關閉場所之後留下的分身點（布林遮罩）。gone為各人是否被移除，shut為各場所是否被關閉；關閉場所只移除它的非根分身點。"""
    return ~gone[w.mi] & ~(shut[w.me] & (w.ml != 0))


def parts(w, gone, shut):
    """移除之後的連通情形：(最大連通分量的人數, 第二大的人數, 含有人的分量數)，只計沒有被移除的人。"""
    m = remaining(w, gone, shut)
    B = sp.csr_matrix((np.ones(int(m.sum()), np.int8), (w.mi[m], w.N + w.me[m])), shape=(w.N + w.M, w.N + w.M))
    n, label = connected_components(B, directed=False)
    size = np.sort(np.bincount(label[:w.N][~gone], minlength=n))[::-1]
    return int(size[0]), int(size[1]) if n > 1 else 0, int((size > 0).sum())


def repeats(w):
    """隨機順序取幾個：30,000人以下取10個，超過時取5個，以免計算過久。"""
    return 10 if w.N <= 30000 else 5


def orders(s, side):
    """移除的順序：(由大到小的順序, 數個隨機順序)。人依接觸度排列，可關閉的場所依對外人數排列，相同時編號小者在前。

    隨機順序的個數見repeats；亂數流固定，因此結果可以重現。
    """
    w = s.world
    pool, key = (np.arange(w.N), s.degree) if side == "P" else (np.flatnonzero(closable(w) > 0), public_count(w))
    rng = np.random.default_rng([0, PICK[side]])
    return pool[np.argsort(-key[pool], kind="stable")], [rng.permutation(pool) for _ in range(repeats(w))]


def removal_curves(s, tick=lambda: None):
    """各種移除方式下，最大連通分量隨移除比例的變化：每個(對象, 順序, 比例)一列。隨機順序的各欄是數次的平均。"""
    w, rows = s.world, []
    for side, fractions in FRACTIONS.items():
        big, random = orders(s, side)
        for name, group in zip(ORDERS, ([big], random)):
            total = np.zeros((len(fractions), 3))
            for order in group:
                for j, f in enumerate(fractions):
                    gone, shut = np.zeros(w.N, bool), np.zeros(w.M, bool)
                    (gone if side == "P" else shut)[order[:int(round(f * len(order)))]] = True
                    total[j] += parts(w, gone, shut)
                    tick()
            total /= len(group)
            rows += [(TARGET[side], name, float(f), int(round(f * len(group[0]))), a, a / w.N, b, c) for f, (a, b, c) in zip(fractions, total)]
    return pd.DataFrame(rows, columns=["對象", "順序", "移除的比例", "移除的個數", "最大分量的人數", "最大分量占人口的比例", "第二大分量的人數", "分量數"])


def closure_scenarios(s, tick=lambda: None):
    """分類關閉的五種情境：不關閉、分別關閉全部的學校類、職場類與開放場所，以及三類全部關閉。每種情境列出最大連通分量與平均接觸度（D-09）。"""
    w, kind, nobody, rows = s.world, closable(s.world), np.zeros(s.world.N, bool), []
    cases = [("不關閉", np.zeros(w.M, bool)), *((f"關閉全部{CATEGORY_ZH[k]}", kind == k) for k in (1, 2, 3)), ("三類全部關閉", kind > 0)]
    for name, shut in cases:
        big, _, n = parts(w, nobody, shut)
        m = remaining(w, nobody, shut)
        v = World(w.g, w.r, w.o, w.k, w.s, w.t, w.C, w.Q, w.mi[m], w.me[m], w.ml[m])
        rows.append((name, int(shut.sum()), big, big / w.N, n, float(relations.contact_degree(relations.contacts(v)).mean())))
        tick()
    return pd.DataFrame(rows, columns=["情境", "關閉的場所數", "最大分量的人數", "最大分量占人口的比例", "分量數", "平均接觸度"])


def steps(s):
    """移除節點分析共需計算幾次連通分量，供回報進度。"""
    return sum((1 + repeats(s.world)) * len(f) for f in FRACTIONS.values()) + 5


def removal(s, progress=lambda x: None):
    """移除節點分析：(各種移除方式的曲線, 分類關閉的五種情境)兩張表。算過一次後存在Session上。"""
    def make():
        done, total = [0], steps(s)

        def tick():
            done[0] += 1
            progress(done[0] / total)
        return removal_curves(s, tick), closure_scenarios(s, tick)
    return once(s, "removal", make)


def removal_summary(s):
    """移除節點分析的摘要：(每種移除方式一列的表, 說明文字)。門檻為最大連通分量降到人口的HALF以下所需的最小移除比例，範圍內未達到時為NaN。"""
    curves, cases = removal(s)
    rows = []
    for (target, order), g in curves.groupby(["對象", "順序"], sort=False):
        below = g[g["最大分量占人口的比例"] < HALF]
        at = lambda f: float(g.iloc[(g["移除的比例"] - f).abs().argmin()]["最大分量占人口的比例"])
        rows.append((target, order, float(below["移除的比例"].iloc[0]) if len(below) else math.nan, at(0.1), at(0.3)))
    table = pd.DataFrame(rows, columns=["對象", "順序", "降到人口一半以下所需的比例", "移除10%時的最大分量", "移除30%時的最大分量"])
    a, b = cases.iloc[0], cases.iloc[3]
    notes = ["這項分析只看結構上的連通性，不模擬疾病的傳播。關閉場所時，同住者仍留在家裡，其餘的人不再前往；一般家庭無法關閉。",
             f"關閉全部開放場所後，最大分量仍占人口的{b['最大分量占人口的比例']:.1%}（原為{a['最大分量占人口的比例']:.1%}），平均接觸度則由{a['平均接觸度']:.1f}人降為{b['平均接觸度']:.1f}人。"]
    return table, notes
