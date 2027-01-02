"""網絡結構：鄰居的平均度、距離、連通分量、邊權重與場所的群聚係數，都與NetworkX由二分圖直接求得的結果比對。"""
import math
from collections import Counter
import networkx as nx
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from networkx.algorithms import bipartite
from sminet.analysis.session import run
from sminet.charts import DARK, LIGHT, PAGES, draw_page
from sminet.charts.figures import EXTRA, LAYOUT, POLICY
from sminet.charts.projection import SIDES, build, components, distances, giant
from sminet.charts.topology import component_sizes, distance_table, graphs, neighbour_degree, place_clustering, uncorrelated, weight_table
from sminet.core.params import CATEGORY, CATEGORY_ZH, Params


@pytest.fixture(scope="module")
def small():
    return run(Params(), 400, 3)


@pytest.fixture(scope="module")
def ref(small):
    """{側別: NetworkX的投影}；節點為("P",i)或("E",e)，邊的權重為共同鄰居數。"""
    G = small.graph
    return {side: bipartite.weighted_projected_graph(G, [v for v in G if v[0] == side]) for side in "PE"}


@pytest.mark.parametrize("side", "PE")
def test_graphs_are_the_projections(small, ref, side):
    A, d = graphs(small)[side]
    pr = build(small, side)
    assert (A != pr.weight).nnz == 0 and d.tolist() == pr.degree.tolist() == [ref[side].degree((side, i)) for i in range(len(d))]


@pytest.mark.parametrize("side", "PE")
def test_neighbour_degree_matches_networkx(small, ref, side):
    A, d = graphs(small)[side]
    df = neighbour_degree(A, d)
    knn = nx.average_neighbor_degree(ref[side])
    assert df["節點數"].sum() == (d > 0).sum() and (df["度的下界"] <= df["度的上界"]).all() and df["度的下界"].iloc[0] == 1 and df["度的上界"].iloc[-1] >= d.max()
    assert (df["度的下界"].to_numpy()[1:] == df["度的上界"].to_numpy()[:-1] + 1).all() or len(df) < 24     # 區間相接；沒有節點的區間不列出
    for lo, hi, n, mean, y in df.itertuples(index=False):
        who = [i for i in range(len(d)) if lo <= d[i] <= hi]
        assert len(who) == n and math.isclose(mean, d[who].mean()) and math.isclose(y, np.mean([knn[(side, i)] for i in who]))
    assert math.isclose(uncorrelated(d), (d.astype(float) ** 2).mean() / d.mean()) and math.isnan(uncorrelated(np.zeros(3, int)))
    assert neighbour_degree(A[:0, :0], d[:0]).empty


def test_distances_are_the_samples_behind_the_statistics(small, ref):
    w, t, place = small.world, small.topology, build(small, "E").stats
    far = {k: distances(small, k) for k in "PE"}
    assert math.isclose(far["P"].mean(), t["接觸圖平均路徑長度（抽樣）"]) and far["P"].max() == t["接觸圖最大距離（抽樣）"] and len(far["P"]) == t["路徑長度的抽樣對數"]
    assert math.isclose(far["E"].mean(), place["平均路徑長度（抽樣）"]) and far["E"].max() == place["最大距離（抽樣）"] and len(far["E"]) == place["路徑長度的抽樣對數"]
    df = distance_table(small)
    assert df["距離"].tolist() == list(range(1, max(far["P"].max(), far["E"].max()) + 1))
    for k in "PE":
        name = SIDES[k][0]
        assert df[f"{name}的對數"].tolist() == [int((far[k] == x).sum()) for x in df["距離"]] and math.isclose(df[f"{name}的比例"].sum(), 1)
        assert math.isclose((df["距離"] * df[f"{name}的比例"]).sum(), far[k].mean())
    person, place_label = components(w)
    big = max(nx.connected_components(ref["P"]), key=len)
    assert sorted(v[1] for v in big) == giant(person).tolist() and len(giant(place_label)) == len(max(nx.connected_components(ref["E"]), key=len))


def test_component_sizes_match_networkx(small):
    w, df = small.world, component_sizes(small)
    parts = list(nx.connected_components(small.graph))
    people = Counter(sum(1 for v in c if v[0] == "P") for c in parts)
    assert dict(zip(df["分量的人數"], df["分量數"])) == dict(people) and df["分量數"].sum() == len(parts)
    assert df["合計人數"].sum() == w.N and df["合計場所數"].sum() == w.M and df["其中當天未外出的人數"].sum() == (w.o == 0).sum()
    assert (df["合計人數"] == df["分量的人數"] * df["分量數"]).all() and df["分量的人數"].is_monotonic_increasing
    empty = df[df["分量的人數"] == 0]
    assert empty["分量數"].sum() == empty["合計場所數"].sum() == small.topology["無人連結的場所數"]
    stay = sum(1 for c in parts for v in c if v[0] == "P" and w.o[v[1]] == 0 and sum(1 for u in c if u[0] == "P") == 1)
    assert df[df["分量的人數"] == 1]["其中當天未外出的人數"].sum() == stay


def test_weight_table_matches_networkx(small, ref):
    df = weight_table(small)
    for k in "PE":
        name, count = SIDES[k][0], Counter(x["weight"] for *_, x in ref[k].edges(data=True))
        assert dict(zip(df["權重"], df[f"{name}的邊數"])) == {x: count.get(x, 0) for x in df["權重"]} and df[f"{name}的邊數"].sum() == ref[k].number_of_edges()
        assert math.isclose(df[f"{name}的比例"].sum(), 1)
    assert df["權重"].tolist() == list(range(1, max(x["weight"] for g in ref.values() for *_, x in g.edges(data=True)) + 1))


def test_place_clustering_is_the_sample_behind_the_statistics(small, ref):
    df, w = place_clustering(small), small.world
    assert math.isclose(df["群聚係數"].mean(), build(small, "E").stats["平均群聚係數（抽樣）"]) and len(df) == build(small, "E").stats["群聚係數的抽樣節點數"]
    for e, _, kind, d, c in df.itertuples(index=False):
        assert kind == CATEGORY_ZH[CATEGORY[w.s[e]]] and d == ref["E"].degree(("E", e)) and math.isclose(c, nx.clustering(ref["E"], ("E", e)))


@pytest.mark.parametrize("n", [60, 1000])
def test_structure_page_draws(n):
    """實際繪製才驗得到對數刻度與排版；同一個圖形重畫數次，與介面切換外觀時相同。"""
    s = run(Params(), n, 1)
    fig = Figure(figsize=(11, 7.6))
    canvas = FigureCanvasAgg(fig)
    for theme in (LIGHT, DARK, LIGHT):
        panels = draw_page(fig, "structure", s, theme)
        canvas.draw()
        assert len(panels) == 6 == len(fig.axes) and all(len(p.table) and p.points for p in panels)
    assert [*PAGES, *EXTRA, POLICY] == list(LAYOUT) and sum(len(LAYOUT[k]) for k in PAGES) == 34
