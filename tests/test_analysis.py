"""分析層：稀疏矩陣算法必須與NetworkX的標準演算法一致。"""
import math
from dataclasses import replace
import networkx as nx
import numpy as np
import pytest
from matplotlib.figure import Figure
from sminet.analysis.graph import contact_graph, local_clustering, pair_distances, sample_clustering, sample_distances, sample_size
from sminet.analysis.session import Session, run
from sminet.charts import LIGHT, PAGES, draw_page
from sminet.charts.figures import attachment_kernel, time_shares
from sminet.core.params import Params


@pytest.fixture(scope="module")
def small():
    return run(Params(), 300, 7)


def test_degree_and_clustering_match_networkx(small):
    G = contact_graph(small.world)
    assert [d for _, d in sorted(G.degree())] == small.degree.tolist()
    c = nx.clustering(G)
    assert np.allclose(local_clustering(small.contacts, range(300)), [c[i] for i in range(300)])


def test_pair_distances_match_networkx(small):
    """300人的全部90,000對，包括同一人（距離0）與不相連的兩人（-1）。"""
    w = small.world
    far = dict(nx.all_pairs_shortest_path_length(contact_graph(w)))
    a, b = (x.ravel() for x in np.indices((300, 300)))
    want = [far[i].get(j, -1) for i, j in zip(a.tolist(), b.tolist())]
    assert -1 in want and pair_distances(w.mi, w.me, a, b).tolist() == want


@pytest.mark.parametrize("n, m", [(1, 1), (10, 1), (11, 2), (200, 20), (5000, 500), (9999, 1000), (10000, 1000), (100000, 1000)])
def test_sample_size(n, m):
    assert sample_size(n) == m


def test_samples_follow_the_rule(small):
    """抽出的人不重複；抽出的每一對都是最大連通分量中不同的兩人，所以距離至少為1。"""
    w, t = small.world, small.topology
    who, c = sample_clustering(small.contacts)
    assert len(set(who.tolist())) == len(who) == t["群聚係數的抽樣人數"] == 30 and math.isclose(c.mean(), t["接觸圖平均群聚係數（抽樣）"])
    giant = np.array(sorted(max(nx.connected_components(contact_graph(w)), key=len)))
    d = sample_distances(w.mi, w.me, giant, w.N)
    assert len(d) == t["路徑長度的抽樣對數"] == 30 and d.min() >= 1 and math.isclose(d.mean(), t["接觸圖平均路徑長度（抽樣）"])
    assert len(sample_distances(w.mi, w.me, giant[:1], w.N)) == 0


def test_sampled_means_agree_with_whole_network():
    """2,000人網絡：200次抽樣的平均與全體的平均相差不超過4個標準誤，因此抽樣沒有偏差。"""
    s = run(Params(), 2000, 5)
    w, G = s.world, nx.from_scipy_sparse_array(s.contacts)
    giant = np.array(sorted(max(nx.connected_components(G), key=len)))
    a, b = np.triu_indices(len(giant), 1)
    exact = local_clustering(s.contacts, range(2000)).mean(), np.mean([pair_distances(w.mi, w.me, giant[x], giant[y]).mean() for x, y in zip(np.array_split(a, 40), np.array_split(b, 40))])
    X = np.array([(sample_clustering(s.contacts, i)[1].mean(), sample_distances(w.mi, w.me, giant, w.N, i).mean()) for i in range(200)])
    assert (np.abs(X.mean(0) - exact) < 4 * X.std(0, ddof=1) / 200 ** 0.5).all()


def test_bipartite_graph(small):
    G = small.graph
    assert nx.is_bipartite(G) and G.number_of_edges() == len(small.world.mi)
    assert all(G.nodes[v]["bipartite"] == (v[0] == "E") for v in G)


def test_attachment_kernel_follows_theory():
    s = run(Params(), 5000, 3)
    x, y, hits = attachment_kernel(s.trace, s.params)
    z = (y / (x + 1) - 1) * np.sqrt(hits)
    assert len(x) >= 8 and np.abs(z).max() < 4.5


def test_time_shares_table(small):
    X = time_shares(small)
    here = np.bincount(small.world.r, minlength=len(X)) > 0      # 小型人口中可能沒有某些角色
    assert np.allclose(X.sum(1), here)


def test_analysis_is_deterministic(small):
    again = run(Params(), 300, 7)
    assert again.topology == small.topology and again.estimates == small.estimates


def test_session_without_trace(small):
    s = Session(small.params, small.world, small.seed, small.lost, None).analyse()
    assert "gamma" not in s.estimates and s.topology == small.topology


@pytest.mark.parametrize("extra", [(), (0.1,), (0.1, 0.2, 0.3)])
def test_household_table_of_any_length(extra):
    """家庭規模的類別數可以不是預設的9項；分析與圖表都須能處理。"""
    p = replace(Params(), hh_w=Params().hh_w + extra)
    s = run(p, 1000, 1)
    page = draw_page(Figure(figsize=(12, 8)), "people", s, LIGHT)
    assert all(v is True for v in s.axioms.values()) and len(page) == 6


@pytest.mark.parametrize("n", [50, 100])
def test_every_chart_page_works_for_small_populations(n):
    """人口過少時選擇次數不足，圖表須註明而非中斷。"""
    s = run(Params(), n, 2)
    for page in PAGES:
        assert all(len(x.table) for x in draw_page(Figure(figsize=(12, 8)), page, s, LIGHT))
