"""單模投影：接觸關係圖與場所關係圖的邊、統計與鄰域子圖，都與NetworkX由二分圖直接求得的投影比對。"""
import math
import networkx as nx
import numpy as np
import pytest
from matplotlib.figure import Figure
from networkx.algorithms import bipartite
from sminet.analysis.graph import local_clustering, pair_distances, sample_clustering
from sminet.analysis.session import run
from sminet.charts import LIGHT
from sminet.charts.figures import draw_degree
from sminet.charts.projection import SIDES, build, layout, neighbourhood, neighbours, place_components
from sminet.core.params import Params


@pytest.fixture(scope="module")
def small():
    return run(Params(), 400, 3)


@pytest.fixture(scope="module")
def both(small):
    """{側別: (本程式的投影, NetworkX的投影)}；NetworkX的節點為("P",i)或("E",e)，邊的權重為共同鄰居數。"""
    G = small.graph
    return {side: (build(small, side), bipartite.weighted_projected_graph(G, [v for v in G if v[0] == side])) for side in "PE"}


def blue_edges(G, side):
    """對照用：兩端有共同鄰居，而且雙方連到這個鄰居的分身點都是固定分身點的節點對。"""
    out = set()
    for v in G:
        if v[0] != side:
            fixed = sorted(u for u in G[v] if G[v][u]["fixed"])
            out |= {(a[1], b[1]) for i, a in enumerate(fixed) for b in fixed[i + 1:]}
    return out


@pytest.mark.parametrize("side", "PE")
def test_edges_weights_and_degrees_match_networkx(both, side):
    pr, ref = both[side]
    A, n = pr.weight.tocoo(), pr.weight.shape[0]
    assert sorted(ref) == [(side, i) for i in range(n)] and (A.row < A.col).all()
    assert {(int(a), int(b)): int(x) for a, b, x in zip(A.row, A.col, A.data)} == {tuple(sorted((a[1], b[1]))): d["weight"] for a, b, d in ref.edges(data=True)}
    assert pr.degree.tolist() == [ref.degree((side, i)) for i in range(n)]


@pytest.mark.parametrize("side", "PE")
def test_blue_edges_are_fixed_on_both_ends(small, both, side):
    pr = both[side][0]
    B = pr.blue.tocoo()
    want = blue_edges(small.graph, side)
    assert want and {(int(a), int(b)) for a, b in zip(B.row, B.col)} == want and (B.data == 1).all()
    assert pr.blue_degree.tolist() == [sum(i in e for e in want) for i in range(len(pr.degree))]


@pytest.mark.parametrize("side", "PE")
def test_statistics_match_networkx(both, side):
    pr, ref = both[side]
    s, d, n = pr.stats, pr.degree, len(pr.degree)
    _, node, b, o, deg, wt = SIDES[side]
    parts = sorted(nx.connected_components(ref), key=len)
    assert s[f"節點數（{node}）"] == n and s["邊數"] == ref.number_of_edges() == s[f"　{b}的邊數"] + s[f"　{o}的邊數"]
    assert math.isclose(s["密度"], nx.density(ref)) and math.isclose(s[f"平均度（{deg}）"], 2 * ref.number_of_edges() / n)
    assert math.isclose(s[f"　{b}的平均"] + s[f"　{o}的平均"], s[f"平均度（{deg}）"])
    assert s["度的中位數"] == np.median(d) and s["最大度"] == max(x for _, x in ref.degree())
    assert s["連通分量數"] == len(parts) and math.isclose(s["最大連通分量占全部節點的比例"], len(parts[-1]) / n)
    assert math.isclose(s["度同配係數"], nx.degree_assortativity_coefficient(ref), abs_tol=1e-9)
    w = [x["weight"] for *_, x in ref.edges(data=True)]
    assert math.isclose(s[f"平均邊權重（{wt}）"], np.mean(w)) and s["最大邊權重"] == max(w)
    who, c = sample_clustering(pr.weight)
    assert s["群聚係數的抽樣節點數"] == len(who) and math.isclose(s["平均群聚係數（抽樣）"], np.mean([nx.clustering(ref, (side, int(i))) for i in who]))
    assert s["路徑長度的抽樣對數"] == len(who) and 1 < s["平均路徑長度（抽樣）"] <= s["最大距離（抽樣）"]


def test_contact_statistics_agree_with_summary(small, both):
    s, t = both["P"][0].stats, small.topology
    assert s["邊數"] == t["接觸圖邊數"] and s["連通分量數"] == t["連通分量數（含人者）"] and s["平均群聚係數（抽樣）"] == t["接觸圖平均群聚係數（抽樣）"]
    assert s["平均路徑長度（抽樣）"] == t["接觸圖平均路徑長度（抽樣）"] and s["孤立節點數（沒有接觸者）"] == int((small.degree == 0).sum())
    assert s["超級節點數"] == len(small.supers) and s["超級節點的接觸度門檻"] == small.degree[small.supers].min()


def test_place_statistics(small, both):
    pr, ref = both["E"]
    s, w = pr.stats, small.world
    empty = sum(1 for v in small.graph if v[0] == "E" and small.graph.degree(v) == 0)
    assert s["　其中沒有人連結的場所"] == empty and s["孤立節點數（沒有相鄰場所）"] == sum(1 for _, x in ref.degree() if x == 0) >= empty
    assert s["連通分量數"] == small.topology["連通分量數（含人者）"] + empty == len(np.unique(place_components(w)))
    d = np.array([x for _, x in sorted(ref.degree())])
    home = w.s < 4
    assert math.isclose(s["　家庭類的平均度"], d[home].mean()) and math.isclose(s["　開放場所的平均度"], d[w.s >= 10].mean())


def test_place_distances_match_networkx(small, both):
    """場所與人互換角色後，pair_distances給出場所關係圖上的距離，包括同一個場所（0）與不相連的場所（-1）。"""
    w, ref = small.world, both["E"][1]
    seen = np.unique(w.me)[:120]                          # 只取有人連結的場所；沒有人的場所不在分身點之中
    far = dict(nx.all_pairs_shortest_path_length(ref))
    a, b = (seen[x.ravel()] for x in np.indices((len(seen), len(seen))))
    want = [far[("E", int(i))].get(("E", int(j)), -1) for i, j in zip(a, b)]
    assert -1 in want and pair_distances(w.me, w.mi, a, b).tolist() == want


@pytest.mark.parametrize("side", "PE")
def test_neighbourhood_is_the_induced_subgraph(both, side):
    pr, ref = both[side]
    busiest, quiet = int(np.argmax(pr.degree)), int(np.argmin(pr.degree))
    for v in (busiest, quiet, 7):
        nb, wt, blue = neighbours(pr, v)
        assert sorted(nb.tolist()) == sorted(u[1] for u in ref[(side, v)]) and wt.tolist() == [ref[(side, v)][(side, int(u))]["weight"] for u in nb]
        assert blue.tolist() == sorted(blue.tolist(), reverse=True)                    # 藍色邊在前
        for limit in (5, 10 ** 6):
            nodes, edges, hidden = neighbourhood(pr, v, limit)
            assert nodes[0] == v and nodes[1:] == nb[:limit].tolist() and hidden == len(nb) - len(nodes) + 1
            H = ref.subgraph([(side, x) for x in nodes])
            assert {(a, b): x for a, b, x, _ in edges} == {tuple(sorted((a[1], b[1]))): d["weight"] for a, b, d in H.edges(data=True)}
            P = layout(nodes, edges)
            assert set(P) == set(nodes) and P == layout(nodes, edges) and all(math.isfinite(x) for xy in P.values() for x in xy)
    assert math.isclose(local_clustering(pr.weight, [busiest])[0], nx.clustering(ref, (side, busiest)))


@pytest.mark.parametrize("n", [1, 2, 50])
def test_tiny_populations(n):
    """人口極少時，沒有邊或只有一個節點也必須能計算與繪圖。"""
    seed = next(x for x in range(200) if feasible(n, x))
    s = run(Params(), n, seed)
    for side in "PE":
        pr = build(s, side)
        assert len(pr.stats) >= 24 and all(isinstance(v, (int, float)) for v in pr.stats.values())
        nodes, edges, hidden = neighbourhood(pr, 0, 10)
        assert nodes[0] == 0 and hidden >= 0 and set(layout(nodes, edges)) == set(nodes)
        assert draw_degree(Figure(figsize=(4, 3)), pr, LIGHT) is not None


def feasible(n, seed):
    from sminet.core.generator import Infeasible, generate
    try:
        generate(Params(), n, seed)
        return True
    except Infeasible:
        return False
