"""轉為NetworkX圖形，並計算二分網絡與接觸網絡的拓撲指標。"""
from __future__ import annotations
import math
import networkx as nx
import numpy as np
from ..core.params import CATEGORY, CATEGORY_ZH, NONE, ROLE_ZH, ROLES, TYPES
from ..core.relations import acquaintance, contacts
from ..core.structure import place_name, shares

KIND = ("根", "第一固定", "第二固定")
PICK_PEOPLE, PICK_PAIRS = 101, 102      # 抽樣用的亂數流編號；生成網絡只用第1至17號流，因此抽樣與網絡彼此獨立


def bipartite_graph(p, w):
    """二分圖：節點("P",i)與("E",e)，邊為社會分身點，附標籤與時間份額。"""
    G = nx.Graph(name="social mirror identity network")
    G.add_nodes_from((("P", i), {"bipartite": 0, "role": ROLES[r], "role_zh": ROLE_ZH[r], "age_band": int(g), "out": int(o), "k": int(k)})
                     for i, (r, g, o, k) in enumerate(zip(w.r, w.g, w.o, w.k)))
    G.add_nodes_from((("E", e), {"bipartite": 1, "type": TYPES[s], "business": TYPES[t] if t != NONE else "", "type_zh": place_name(w, e), "category_zh": CATEGORY_ZH[CATEGORY[s]], "capacity": int(c), "quota": int(q)})
                     for e, (s, t, c, q) in enumerate(zip(w.s, w.t, w.C, w.Q)))
    x = shares(p, w, 0)
    G.add_edges_from((("P", int(i)), ("E", int(e)), {"label": int(l), "kind": KIND[l] if l <= 2 else "隨機",
                                                     "fixed": bool(l <= 2), "time_share": float(t)})
                     for i, e, l, t in zip(w.mi, w.me, w.ml, x))
    return G


def contact_graph(w, max_edges=400_000):
    """接觸圖（人的單模投影）；邊的close屬性表示是否熟識。邊數過多時拒絕，以免耗盡記憶體。"""
    W, A = contacts(w).tocoo(), acquaintance(w)
    if W.nnz > max_edges:
        raise ValueError(f"接觸圖有{W.nnz:,}條邊，超過上限{max_edges:,}")
    close = np.asarray(A[W.row, W.col]).ravel() > 0
    G = nx.Graph()
    G.add_nodes_from(range(w.N))
    G.add_edges_from((int(i), int(j), {"weight": int(v), "close": bool(c)}) for i, j, v, c in zip(W.row, W.col, W.data, close))
    return G


def sample_size(N):
    """群聚係數的抽樣人數，也是路徑長度的抽樣對數：10,000人以上為1,000，不足者按比例下降（每10人抽1），小數進位，因此至少為1。"""
    return min(1000, -(-N // 10))


def local_clustering(W, nodes, block=250):
    """指定節點在接觸圖中的群聚係數；接觸少於2人者為0。直接以稀疏矩陣計算，不必建立整個圖；分批進行以節省記憶體。"""
    B = (W > 0).astype(np.int32)
    B = (B + B.T).tocsr()
    nodes, out = np.asarray(nodes), []
    for x in range(0, len(nodes), block):
        S = B[nodes[x:x + block]]
        d = np.diff(S.indptr)
        linked = np.asarray((S @ B).multiply(S).sum(1)).ravel()      # 接觸者之中彼此接觸的對數，每對計2次
        out.append(np.where(d < 2, 0.0, linked / np.maximum(1, d * (d - 1.0))))
    return np.concatenate(out)


def sample_clustering(W, seed=0):
    """依sample_size不重複地隨機抽人；回傳(抽出的人, 各人的群聚係數)。"""
    N = W.shape[0]
    who = np.sort(np.random.default_rng([seed, PICK_PEOPLE]).choice(N, sample_size(N), replace=False))
    return who, local_clustering(W, who)


def pair_distances(mi, me, a, b):
    """第j對的兩人a[j]與b[j]在接觸圖中的距離；不相連者為-1。

    接觸圖上兩人的距離恰為二分圖距離的一半，因此直接在分身點(mi, me)上計算：每一步由人到場所，再由場所到人。
    全部的起點同時搜尋；每個人以一列位元記錄哪些起點已經到達他，位元j對應第j對。
    """
    j = np.arange(len(a))
    word, bit = j >> 6, np.uint64(1) << (j & 63).astype(np.uint64)
    reach = np.zeros((int(mi.max()) + 1, (len(a) + 63) // 64), np.uint64)
    np.bitwise_or.at(reach, (a, word), bit)
    out = np.where(a == b, 0, -1)
    by_place, by_person = np.argsort(me, kind="stable"), np.argsort(mi, kind="stable")
    heads = lambda x: np.flatnonzero(np.r_[True, x[1:] != x[:-1]])      # 排序後每一組的第一個位置
    place, person = heads(me[by_place]), heads(mi[by_person])
    row = np.unique(me, return_inverse=True)[1][by_person]              # 各分身點的場所在at_place中的列
    who, step = mi[by_person][person], 0
    while (out < 0).any():
        step += 1
        at_place = np.bitwise_or.reduceat(reach[mi[by_place]], place)
        new = reach.copy()
        new[who] = np.bitwise_or.reduceat(at_place[row], person)
        if np.array_equal(new, reach):                                  # 不再擴大，其餘各對不相連
            break
        reach = new
        out[(out < 0) & (reach[b, word] & bit != 0)] = step
    return out


def sample_distances(mi, me, people, N, seed=0):
    """由people（最大連通分量中的人）依sample_size隨機抽出若干對，每對為不同的兩人；回傳各對的距離。people不足2人時為空陣列。"""
    n, m = len(people), sample_size(N)
    if n < 2:
        return np.empty(0, int)
    rng = np.random.default_rng([seed, PICK_PAIRS])
    a = rng.integers(n, size=m)
    b = (a + rng.integers(1, n, size=m)) % n
    return pair_distances(mi, me, people[a], people[b])


def topology(G, w, W, degree, seed=0):
    """網絡指標。群聚係數與路徑長度的抽樣數由sample_size決定。"""
    N = len(degree)
    parts = list(nx.connected_components(G))
    size = [sum(1 for v in c if v[0] == "P") for c in parts]
    comps = sorted((x for x in size if x), reverse=True)
    giant = parts[int(np.argmax(size))]
    people = np.array(sorted(v[1] for v in giant if v[0] == "P"))      # 集合的走訪次序每次啟動不同，排序後抽樣才可重現
    who, c = sample_clustering(W, seed)
    far = sample_distances(w.mi, w.me, people, N, seed)
    n2 = N * (N - 1) / 2
    return {
        "二分圖節點數（人＋場所）": G.number_of_nodes(), "二分圖邊數（分身點）": G.number_of_edges(),
        "連通分量數（含人者）": len(comps), "無人連結的場所數": size.count(0), "最大連通分量占人口比例": comps[0] / N,
        "接觸圖邊數": int(W.nnz), "接觸圖密度": W.nnz / n2 if n2 else math.nan,
        "接觸圖平均群聚係數（抽樣）": float(c.mean()), "接觸圖平均路徑長度（抽樣）": float(far.mean()) if len(far) else math.nan,
        "接觸圖最大距離（抽樣）": int(far.max()) if len(far) else 0,
        "同規模隨機圖之平均路徑長度 lnN/ln⟨d⟩": math.log(N) / math.log(degree.mean()) if degree.mean() > 1 else math.nan,
        "群聚係數的抽樣人數": len(who), "路徑長度的抽樣對數": len(far),
    }
