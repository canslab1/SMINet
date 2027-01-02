"""網絡結構：兩個單模投影（見projection）在度以外的性質，包括鄰居的平均度、距離、連通分量、邊權重，以及各類場所的度與群聚係數。只供圖表顯示。"""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..analysis.graph import sample_clustering
from ..core.params import CATEGORY, CATEGORY_ZH
from ..core.relations import contact_degree
from ..core.structure import place_name
from .mixing import once
from .projection import SIDES, components, distances, place_links


def graphs(s):
    """兩個投影的(權重矩陣, 各節點的度)：{"P": 接觸關係圖, "E": 場所關係圖}。矩陣都是上三角。"""
    def make():
        Y = place_links(s.world)[0]
        return {"P": (s.contacts, s.degree), "E": (Y, contact_degree(Y))}
    return once(s, "graphs", make)


def by_degree(d, y, bins=24):
    """依節點的度分組，求各組y的平均。度相近的節點以對數等距的區間合併，區間的端點取整數；度為0的節點不計入。

    回傳每個區間一列的表：度的下界與上界、節點數、節點的平均度、y的平均（欄名為「平均」）。沒有節點的區間不列出。
    """
    ok = d > 0
    rows = []
    if ok.any():
        x, y = d[ok], np.asarray(y, float)[ok]
        edge = np.unique(np.round(np.geomspace(1, x.max() + 1, bins + 1)).astype(np.int64))
        which = np.searchsorted(edge, x, side="right") - 1
        for k in np.unique(which):
            m = which == k
            rows.append((int(edge[k]), int(edge[k + 1]) - 1, int(m.sum()), float(x[m].mean()), float(y[m].mean())))
    return pd.DataFrame(rows, columns=["度的下界", "度的上界", "節點數", "平均度", "平均"])


def neighbour_degree(A, d, bins=24):
    """鄰居的平均度對度的關係：每個節點先求其鄰居的度的平均，再依節點自己的度分組平均（見by_degree）。度為0的節點沒有鄰居，不計入。"""
    A = A.tocoo()
    total = np.bincount(A.row, weights=d[A.col], minlength=len(d)) + np.bincount(A.col, weights=d[A.row], minlength=len(d))      # 各節點的鄰居的度的總和
    return by_degree(d, total / np.maximum(d, 1), bins).rename(columns={"平均": "鄰居的平均度"})


def uncorrelated(d):
    """度不相關的網絡中，鄰居的平均度：⟨d²⟩/⟨d⟩，與節點自己的度無關。沒有邊時為NaN。"""
    return float((d.astype(float) ** 2).mean() / d.mean()) if d.mean() > 0 else float("nan")


def distance_table(s):
    """抽樣的距離分布：每個距離一列，列出兩個投影各有幾對與所占的比例。樣本與統計表的平均路徑長度相同；兩個投影都沒有樣本時為空表。"""
    far = {k: distances(s, k) for k in SIDES}
    top = max((int(x.max()) for x in far.values() if len(x)), default=0)
    out = pd.DataFrame({"距離": np.arange(1, top + 1)})
    for k, x in far.items():
        n = np.bincount(x, minlength=top + 1)[1:top + 1] if len(x) else np.zeros(top, np.int64)
        out[f"{SIDES[k][0]}的對數"], out[f"{SIDES[k][0]}的比例"] = n, n / max(1, len(x))
    return out


def component_sizes(s):
    """連通分量的大小分布：依分量的人數分組，每種人數一列，列出分量數、合計的人數與場所數，以及其中當天沒有外出的人數。

    兩個投影的連通分量都與二分網絡的相同。人數為0的一列是沒有人連結的場所，各自成為一個分量。
    """
    w = s.world
    person, place = components(w)
    n = int(max(person.max(), place.max())) + 1
    people, places = np.bincount(person, minlength=n), np.bincount(place, minlength=n)
    home = np.bincount(person, weights=(w.o == 0), minlength=n).astype(np.int64)
    rows = [(int(k), int((people == k).sum()), int(people[people == k].sum()), int(places[people == k].sum()), int(home[people == k].sum())) for k in np.unique(people)]
    return pd.DataFrame(rows, columns=["分量的人數", "分量數", "合計人數", "合計場所數", "其中當天未外出的人數"])


def weight_table(s):
    """邊權重的分布：每個權重一列，列出兩個投影各有幾條邊與所占的比例。權重是共同場所數（接觸關係圖）或共同人數（場所關係圖）。"""
    G = graphs(s)
    top = max((int(A.data.max()) for A, _ in G.values() if A.nnz), default=0)
    out = pd.DataFrame({"權重": np.arange(1, top + 1)})
    for k, (A, _) in G.items():
        n = np.bincount(A.data, minlength=top + 1)[1:top + 1]
        out[f"{SIDES[k][0]}的邊數"], out[f"{SIDES[k][0]}的比例"] = n, n / max(1, A.nnz)
    return out


def place_clustering(s):
    """抽樣場所的群聚係數：每個場所一列，列出型別、類別、相鄰場所數與群聚係數。樣本與場所關係圖統計表的平均群聚係數相同。"""
    def make():
        w, (Y, d) = s.world, graphs(s)["E"]
        who, c = sample_clustering(Y)
        return pd.DataFrame({"場所": who, "型別": [place_name(w, e) for e in who], "類別": [CATEGORY_ZH[CATEGORY[w.s[e]]] for e in who], "相鄰場所數": d[who], "群聚係數": c})
    return once(s, "place_clustering", make)
