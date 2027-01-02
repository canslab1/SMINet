"""單模投影：接觸關係圖（人）與場所關係圖（場所）的統計、鄰域子圖與度分布。只供介面與圖表顯示，不改變網絡，也不屬於規範的條文。

二分網絡的兩側各有一個單模投影：
    接觸關係圖  節點為人。兩人同一天連結至少一個共同場所即相連，也就是接觸圖（D-08）；邊的權重為共同場所數。
                兩人熟識（D-07）的邊為緊密接觸，其餘為偶然接觸。
    場所關係圖  節點為場所。兩個場所同一天至少有一位共同的人即相連；邊的權重為共同人數。
                至少有一人以固定分身點同時連結兩個場所的邊為固定連結，其餘為隨機連結。
一個場所的全部成員在接觸關係圖中構成完全子圖；一個人的全部場所在場所關係圖中也構成完全子圖。
兩個投影都以上三角稀疏矩陣表示（元素(a,b)只在a<b時儲存），與core.relations相同。
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from ..analysis.graph import sample_clustering, sample_distances
from ..core.params import CATEGORY, CATEGORY_ZH
from ..core.relations import contact_degree
from .figures import _ccdf, _legend, _plain_log, _style

# 各投影的用語：(分頁名稱, 節點, 藍色邊, 橘色邊, 度的名稱, 權重的名稱)
SIDES = {"P": ("接觸關係圖", "人", "緊密接觸", "偶然接觸", "接觸度", "共同場所數"),
         "E": ("場所關係圖", "場所", "固定連結", "隨機連結", "相鄰場所數", "共同人數")}


@dataclass
class Projection:
    """一個單模投影及其統計。矩陣都是上三角。"""
    side: str                  # "P"為接觸關係圖，"E"為場所關係圖
    weight: object             # 邊的權重：共同場所數（人）或共同人數（場所）
    blue: object               # 藍色邊：緊密接觸（人）或固定連結（場所），元素為1
    degree: np.ndarray         # 各節點的度
    blue_degree: np.ndarray    # 各節點的藍色邊數
    stats: dict                # 整個網絡的統計，依顯示的次序排列


def place_links(w):
    """場所關係圖：回傳(共同人數, 固定連結)兩個上三角矩陣。作法與core.relations的投影相同，只是改由場所一側相乘。"""
    def side(m):
        X = sp.csr_matrix((np.ones(int(m.sum()), np.int32), (w.me[m], w.mi[m])), shape=(w.M, w.N))
        A = sp.triu((X @ X.T).tocsr(), k=1).tocsr()
        A.eliminate_zeros()
        return A
    Y, F = side(np.ones(len(w.mi), bool)), side(w.ml <= 2)
    F.data[:] = 1                                         # 只記錄有無，不記錄有幾個人以固定分身點連結兩端
    return Y, F


def place_components(w):
    """各場所所屬連通分量的編號。場所關係圖的連通分量與二分網絡的相同；沒有人連結的場所各自成為一個分量。"""
    B = sp.csr_matrix((np.ones(len(w.mi), np.int8), (w.mi, w.N + w.me)), shape=(w.N + w.M, w.N + w.M))
    return connected_components(B, directed=False)[1][w.N:]


def assortativity(A, d):
    """度同配係數：每條邊兩端之度的皮爾森相關係數，每條邊依兩個方向各計一次。沒有邊或各端的度全部相同時為NaN。"""
    A = A.tocoo()
    x, y = d[np.r_[A.row, A.col]].astype(float), d[np.r_[A.col, A.row]].astype(float)
    return float(np.corrcoef(x, y)[0, 1]) if len(x) and x.std() > 0 else math.nan


def _stats(side, A, blue, d, blue_d, density, parts, giant, c, far, n_c, n_far, ln, middle=(), tail=()):
    """組成統計表。middle插在最大度之後，tail插在邊權重之後；兩者都是(名稱, 數值)的序列。"""
    _, node, b, o, deg, wt = SIDES[side]
    mean = lambda x: float(x.mean()) if len(x) else math.nan
    return dict([(f"節點數（{node}）", len(d)), ("邊數", int(A.nnz)), (f"　{b}的邊數", int(blue.nnz)), (f"　{o}的邊數", int(A.nnz - blue.nnz)), ("密度", density),
                 (f"平均度（{deg}）", mean(d)), (f"　{b}的平均", mean(blue_d)), (f"　{o}的平均", mean(d - blue_d)),
                 ("度的中位數", float(np.median(d))), ("最大度", int(d.max())), *middle,
                 ("連通分量數", parts), ("最大連通分量占全部節點的比例", giant),
                 ("平均群聚係數（抽樣）", c), ("同密度隨機圖的群聚係數", density), ("平均路徑長度（抽樣）", far[0]), ("最大距離（抽樣）", far[1]),
                 ("同規模隨機圖的平均路徑長度 ln n/ln⟨d⟩", ln), ("度同配係數", assortativity(A, d)),
                 (f"平均邊權重（{wt}）", mean(A.data)), ("最大邊權重", int(A.data.max()) if A.nnz else 0), *tail,
                 ("群聚係數的抽樣節點數", n_c), ("路徑長度的抽樣對數", n_far)])


def contact_projection(s):
    """接觸關係圖。度、連通分量、群聚係數與路徑長度都取自Session，因此與驗證總表的數字相同。"""
    W, t, d = s.contacts, s.topology, s.degree
    blue = W.multiply(s.known > 0).tocsr()                # 緊密接觸：有接觸而且熟識（D-08）
    blue.eliminate_zeros()
    blue.data[:] = 1
    cut = int(d[s.supers].min()) if len(s.supers) else 0
    stats = _stats("P", W, blue, d, s.close_degree, t["接觸圖密度"], t["連通分量數（含人者）"], t["最大連通分量占人口比例"], t["接觸圖平均群聚係數（抽樣）"],
                   (t["接觸圖平均路徑長度（抽樣）"], t["接觸圖最大距離（抽樣）"]), t["群聚係數的抽樣人數"], t["路徑長度的抽樣對數"], t["同規模隨機圖之平均路徑長度 lnN/ln⟨d⟩"],
                   [("孤立節點數（沒有接觸者）", int((d == 0).sum()))], [("超級節點數", len(s.supers)), ("超級節點的接觸度門檻", cut)])
    return Projection("P", W, blue, d, s.close_degree, stats)


def place_projection(s):
    """場所關係圖。群聚係數與路徑長度的抽樣規則與接觸關係圖相同（analysis.graph的sample_size），路徑長度只在最大連通分量內抽樣。"""
    w = s.world
    Y, F = place_links(w)
    d, fd = contact_degree(Y), contact_degree(F)
    part = place_components(w)
    size = np.bincount(part)
    giant = np.flatnonzero(part == np.argmax(size))
    who, c = sample_clustering(Y)
    far = sample_distances(w.me, w.mi, giant, w.M)        # 場所與人互換角色：每一步由場所到人，再由人到場所
    n2, cat = w.M * (w.M - 1) / 2, np.array(CATEGORY)[w.s]
    by_cat = [(f"　{name}的平均度", float(d[cat == k].mean()) if (cat == k).any() else math.nan) for k, name in enumerate(CATEGORY_ZH)]
    stats = _stats("E", Y, F, d, fd, Y.nnz / n2 if n2 else math.nan, len(size), len(giant) / w.M, float(c.mean()),
                   (float(far.mean()) if len(far) else math.nan, int(far.max()) if len(far) else 0), len(who), len(far),
                   math.log(w.M) / math.log(d.mean()) if d.mean() > 1 else math.nan,
                   [*by_cat, ("孤立節點數（沒有相鄰場所）", int((d == 0).sum())), ("　其中沒有人連結的場所", int(s.topology["無人連結的場所數"]))])
    return Projection("E", Y, F, d, fd, stats)


def build(s, side):
    """依side建立接觸關係圖（"P"）或場所關係圖（"E"）。"""
    return contact_projection(s) if side == "P" else place_projection(s)


def neighbours(pr, v):
    """節點v的全部鄰居：回傳(鄰居, 各邊的權重, 各邊是否為藍色邊)，依藍色邊在前、權重由大到小、編號由小到大排列。"""
    def both(A):
        row, col = A[v], A[:, v].tocoo()                  # 矩陣只存上三角，鄰居分布於第v列與第v行
        return np.r_[row.indices, col.row], np.r_[row.data, col.data]
    nb, wt = both(pr.weight)
    blue = np.isin(nb, both(pr.blue)[0])
    order = np.lexsort((nb, -wt, ~blue))
    return nb[order], wt[order], blue[order]


def neighbourhood(pr, v, limit):
    """焦點v與其鄰居（依neighbours的次序取前limit個）所構成的子圖。

    回傳(節點, 邊, 未畫出的鄰居數)。節點的第一個是v；邊為(a, b, 權重, 是否為藍色邊)，包含鄰居彼此之間的邊。
    """
    nb = neighbours(pr, v)[0]
    shown = nb[:limit]
    nodes = np.sort(np.r_[v, shown])
    sub = pr.weight[nodes][:, nodes].tocoo()
    blue = np.asarray(pr.blue[nodes][:, nodes][sub.row, sub.col]).ravel() > 0 if sub.nnz else np.zeros(0, bool)
    edges = [(int(nodes[a]), int(nodes[b]), int(x), bool(k)) for a, b, x, k in zip(sub.row, sub.col, sub.data, blue)]
    return [int(v), *map(int, shown)], edges, len(nb) - len(shown)


def layout(nodes, edges, seed=1):
    """以NetworkX的spring_layout安排子圖的位置，回傳{節點: (x, y)}；座標沒有地理意義。

    焦點（nodes的第一個）與每個鄰居都相連，若與其他的邊同樣用力，全部節點會擠成一團；
    因此焦點的邊只用很小的拉力，讓鄰居依彼此之間的邊聚成群。與其他鄰居都不相連者只靠焦點的邊固定位置，
    這條邊改用一般的拉力，以免它們漂到遠處，把其餘節點擠在一起。
    """
    v = nodes[0]
    grouped = {x for a, b, *_ in edges if v not in (a, b) for x in (a, b)}      # 與其他鄰居相連的鄰居
    other = lambda a, b: b if a == v else a
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from((a, b, {"pull": (0.1 if other(a, b) in grouped else 1.0) if v in (a, b) else 2.0 if k else 1.0}) for a, b, _, k in edges)
    pos = nx.spring_layout(G, weight="pull", seed=seed, iterations=120, k=2.2 / math.sqrt(len(G)))
    return {v: (float(x), float(y)) for v, (x, y) in pos.items()}


def draw_degree(fig, pr, theme):
    """在matplotlib圖形上繪製度的互補累積分布：全部的邊、藍色邊與橘色邊各一條，都以全部節點為分母。"""
    fig.clear()
    fig.set_facecolor(theme.surface)
    ax = fig.subplots()
    _, node, b, o, deg, _ = SIDES[pr.side]
    d = pr.degree
    _style(ax, theme, f"{deg}：互補累積分布", f"占全部{node}的比例；平均{d.mean():.1f}，最大{int(d.max()):,}", f"{deg} d", "Pr(D ≥ d)", "both")
    for name, x, c in (("全部", d, theme.ink), (b, pr.blue_degree, theme.series[0]), (o, d - pr.blue_degree, theme.series[1])):
        if (x > 0).any():
            v, y = _ccdf(x[x > 0])
            ax.plot(v, y * (x > 0).mean(), color=c, linewidth=2, label=name, zorder=3)
    if ax.lines:
        _plain_log(ax, "xy")
        _legend(ax, theme, loc="lower left")
    fig.set_layout_engine("constrained")
    return ax
