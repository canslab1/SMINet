"""摘要表：各角色與各種場所的人數、分身點、接觸度、容量與滿載情形，供介面顯示與匯出。只讀取網絡與Session的導出量。"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from ..core.params import BUSINESS, BUSINESS_ZH, CATEGORY, CATEGORY_ZH, NONE, ROLE_ZH, TYPE_ZH
from ..core.relations import contact_degree
from .mixing import once
from .projection import place_links


def _mean(x):
    """平均值；沒有資料時為NaN。"""
    return float(np.mean(x)) if len(x) else math.nan


def role_table(s):
    """角色摘要表：每個角色一列，最後一列為全體。接觸度、緊密與偶然接觸的定義見D-08與D-09；沒有人的角色只列人數0。"""
    w, d, sup = s.world, s.degree, np.zeros(s.world.N, bool)
    sup[s.supers] = True
    rows = []
    for name, m in [*((ROLE_ZH[r], w.r == r) for r in range(len(ROLE_ZH))), ("全體", np.ones(w.N, bool))]:
        x, n = d[m], int(m.sum())
        rows.append((name, n, n / w.N, _mean(w.o[m]), _mean(s.fixed[m]), _mean(s.random[m]), _mean(x),
                     float(np.median(x)) if n else math.nan, float(np.percentile(x, 90)) if n else math.nan, int(x.max()) if n else 0,
                     _mean(s.close_degree[m]), _mean(s.casual_degree[m]), int(sup[m].sum()), _mean(sup[m])))
    return pd.DataFrame(rows, columns=["角色", "人數", "占人口的比例", "當天外出的比例", "固定分身點數的平均", "隨機分身點數的平均", "接觸度的平均", "接觸度的中位數",
                                       "接觸度的第90百分位", "接觸度的最大值", "緊密接觸度的平均", "偶然接觸度的平均", "超級節點人數", "超級節點的比例"])


def place_table(s):
    """場所型別摘要表：每種場所一列，營業家庭依營業別另列，最後一列為全部場所。

    人數為場所一天內的總人數，滿載率為人數除以容量；固定成員與訪客分別是以固定分身點與隨機分身點連結的人數；
    相鄰場所數是場所關係圖中的度（見projection）。
    """
    w, n = s.world, s.count
    fixed = np.bincount(w.me[w.ml <= 2], minlength=w.M)
    near = once(s, "place_degree", lambda: contact_degree(place_links(w)[0]))
    groups = [(TYPE_ZH[j], CATEGORY_ZH[CATEGORY[j]], (w.s == j) & (w.t == NONE)) for j in range(len(TYPE_ZH))]
    groups += [(BUSINESS_ZH[b], f"{CATEGORY_ZH[0]}（兼營業）", w.t == b) for b in BUSINESS]
    rows = []
    for name, kind, m in [g for g in groups if g[2].any()] + [("全部場所", "", np.ones(w.M, bool))]:
        C, x = w.C[m], n[m]
        rows.append((name, kind, int(m.sum()), float(np.median(C)), int(C.max()), _mean(x), int(x.max()), _mean(x[C > 0] / C[C > 0]),
                     int((x == C).sum()), int((x == 0).sum()), _mean(fixed[m]), _mean(x - fixed[m]), _mean(near[m])))
    return pd.DataFrame(rows, columns=["場所型別", "類別", "場所數", "容量的中位數", "容量的最大值", "人數的平均", "人數的最大值", "平均滿載率",
                                       "額滿的場所數", "無人的場所數", "固定成員的平均", "訪客的平均", "相鄰場所數的平均"])
