"""進階分析：k-核分解與移除節點分析，都與NetworkX在同一個網絡上直接求得的結果比對。"""
import math
import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from networkx.algorithms import bipartite
from sminet.analysis.session import run
from sminet.charts import DARK, LIGHT, draw_page
from sminet.charts.advanced import (FRACTIONS, HALF, ORDERS, TARGET, closable, closure_scenarios, core_by_degree, core_numbers, core_summary, cores, inner, orders,
                                    parts, ready, remaining, removal, removal_summary, repeats, steps)
from sminet.charts.export import export_charts
from sminet.charts.figures import EXTRA
from sminet.charts.projection import SIDES
from sminet.charts.topology import graphs
from sminet.core.params import CATEGORY, NONE, Params


@pytest.fixture(scope="module")
def small():
    return run(Params(), 400, 3)


@pytest.fixture(scope="module")
def ref(small):
    """{側別: NetworkX的投影}。"""
    G = small.graph
    return {side: bipartite.projected_graph(G, [v for v in G if v[0] == side]) for side in "PE"}


def left(s, gone, shut):
    """對照用：以NetworkX求移除之後各連通分量的人數，由大到小。關閉場所只拿掉它的非根分身點。"""
    G = nx.Graph()
    G.add_nodes_from(v for v in s.graph if v[0] == "E" or not gone[v[1]])
    G.add_edges_from((a, b) for a, b, d in s.graph.edges(data=True) if not gone[a[1]] and not (shut[b[1]] and d["label"] != 0))
    return sorted((sum(1 for v in c if v[0] == "P") for c in nx.connected_components(G)), reverse=True)


@pytest.mark.parametrize("side", "PE")
def test_core_numbers_match_networkx(small, ref, side):
    A, d = graphs(small)[side]
    want = nx.core_number(ref[side])
    seen = []
    got = core_numbers(A, d, seen.append)
    assert got.tolist() == [want[(side, i)] for i in range(len(d))] == cores(small)[side].tolist()
    assert seen == sorted(seen) and seen[-1] == 1 and (got <= d).all()
    top = nx.k_core(ref[side])                            # NetworkX的主核，即最內核
    assert sorted(v[1] for v in top) == inner(small, side).tolist() and got.max() == min(x for _, x in top.degree())


def test_core_numbers_of_degenerate_graphs():
    none = sp.csr_matrix((5, 5), dtype=np.int32)
    assert core_numbers(none, np.zeros(5, int)).tolist() == [0] * 5
    path = sp.csr_matrix((np.ones(3, np.int32), ([0, 1, 2], [1, 2, 3])), shape=(4, 4))       # 一條鏈：每個節點都在1-核
    assert core_numbers(path, np.array([1, 2, 2, 1])).tolist() == [1, 1, 1, 1]
    clique = sp.triu(sp.csr_matrix(np.ones((4, 4), np.int32)), k=1).tocsr()                                 # 四人彼此相連：3-核
    assert core_numbers(clique, np.full(4, 3)).tolist() == [3, 3, 3, 3]


def test_core_summary_and_degree_table(small, ref):
    table, notes = core_summary(small)
    C, w = cores(small), small.world
    assert table.columns.tolist() == ["項目", *(SIDES[k][0] for k in "PE")] and len(notes) == 2
    for j, side in enumerate("PE", 1):
        c, d = C[side], graphs(small)[side][1]
        col = dict(zip(table["項目"], table.iloc[:, j]))
        assert col["最大核數"] == c.max() and col["最內核的節點數"] == (c == c.max()).sum() and math.isclose(col["平均核數"], c.mean())
        assert col["度最高的節點的核數"] == c[d.argmax()] and 0.5 < col["核數與度的等級相關"] <= 1
        df = core_by_degree(small, side)
        assert df["節點數"].sum() == (d > 0).sum() and (df["平均核數"] <= df["平均度"] + 1e-9).all()
        for lo, hi, n, _, y in df.itertuples(index=False):
            assert math.isclose(y, c[(d >= lo) & (d <= hi)].mean())
    who = inner(small, "P")                               # 最內核是人數最多的場所的全體到場者，或包含他們
    biggest = int(small.count.max())
    assert C["P"].max() >= biggest - 1 and f"{len(who):,}人" in notes[1] and ready(small, "cores")


def test_parts_match_networkx(small):
    w, rng = small.world, np.random.default_rng(5)
    kind = closable(w)
    assert set(kind[w.t != NONE]) <= {2, 3} and (kind[(w.t == NONE)] == np.array(CATEGORY)[w.s[w.t == NONE]]).all()
    shop = np.flatnonzero(w.t != NONE)
    cases = [(np.zeros(w.N, bool), np.zeros(w.M, bool)), (rng.random(w.N) < 0.3, np.zeros(w.M, bool)), (np.zeros(w.N, bool), kind > 0),
             (np.zeros(w.N, bool), np.isin(np.arange(w.M), shop)), (rng.random(w.N) < 0.2, (kind > 0) & (rng.random(w.M) < 0.5))]
    for gone, shut in cases:
        want = left(small, gone, shut)
        assert parts(w, gone, shut) == (want[0], want[1] if len(want) > 1 else 0, sum(1 for x in want if x))
        keep = remaining(w, gone, shut)
        assert keep[(w.ml == 0) & ~gone[w.mi]].all() and not keep[gone[w.mi]].any()      # 沒被移除的人一定保有根分身點
    gone, shut = cases[3]                                 # 只關閉營業家庭：同住者還在，員工與顧客都不再前往
    keep = remaining(w, gone, shut)
    assert (w.ml[keep & shut[w.me]] == 0).all() and (~keep).sum() == ((w.ml != 0) & shut[w.me]).sum() > 0


def test_removal_curves_match_networkx(small):
    curves, cases = removal(small)
    w = small.world
    assert len(curves) == 2 * sum(map(len, FRACTIONS.values())) and ready(small, "removal") and steps(small) == (1 + repeats(w)) * 72 + 5
    for side in "PE":
        big, random = orders(small, side)
        pool = np.arange(w.N) if side == "P" else np.flatnonzero(closable(w) > 0)
        assert sorted(big.tolist()) == pool.tolist() and len(random) == repeats(w) == 10 and all(sorted(r.tolist()) == pool.tolist() for r in random)
        g = curves[(curves["對象"] == TARGET[side]) & (curves["順序"] == ORDERS[0])]
        assert np.allclose(g["移除的比例"], FRACTIONS[side]) and (np.diff(g["最大分量的人數"]) <= 0).all()
        for f, k, a, share, b, n in g.iloc[::7, 2:].itertuples(index=False):
            gone, shut = np.zeros(w.N, bool), np.zeros(w.M, bool)
            (gone if side == "P" else shut)[big[:k]] = True
            want = left(small, gone, shut)
            assert k == round(f * len(pool)) and (a, b, n) == (want[0], want[1] if len(want) > 1 else 0, sum(1 for x in want if x)) and math.isclose(share, a / w.N)
        r = curves[(curves["對象"] == TARGET[side]) & (curves["順序"] == ORDERS[1])]
        assert (np.diff(r["最大分量的人數"]) <= 1e-9).all() and r["最大分量的人數"].iloc[0] == g["最大分量的人數"].iloc[0]
        mean = np.mean([left(small, *((np.isin(np.arange(w.N), o[:round(0.3 * len(pool))]), np.zeros(w.M, bool)) if side == "P" else
                                      (np.zeros(w.N, bool), np.isin(np.arange(w.M), o[:round(0.3 * len(pool))]))))[0] for o in random])
        assert math.isclose(r[np.isclose(r["移除的比例"], 0.3)]["最大分量的人數"].iloc[0], mean)
    assert (curves[curves["順序"] == ORDERS[0]]["最大分量的人數"].to_numpy() <= curves[curves["順序"] == ORDERS[1]]["最大分量的人數"].to_numpy() + 1e-9).mean() > 0.9


def test_closure_scenarios(small):
    w, cases = small.world, closure_scenarios(small)
    kind = closable(w)
    assert cases["情境"].tolist() == ["不關閉", "關閉全部學校類", "關閉全部職場類", "關閉全部開放場所", "三類全部關閉"]
    assert cases["關閉的場所數"].tolist() == [0, *(int((kind == k).sum()) for k in (1, 2, 3)), int((kind > 0).sum())]
    base, last = cases.iloc[0], cases.iloc[-1]
    assert base["平均接觸度"] == small.degree.mean() and math.isclose(base["最大分量占人口的比例"], small.topology["最大連通分量占人口比例"])
    assert base["分量數"] == small.topology["連通分量數（含人者）"] and (cases["平均接觸度"][1:] < base["平均接觸度"]).all()
    assert small.lock_degree.mean() <= last["平均接觸度"] < small.lock_degree.mean() + 0.5      # 三類全關時只比緊急狀態（D-15）多出機構內的照顧人員
    for name, shut in (("關閉全部開放場所", kind == 3), ("三類全部關閉", kind > 0)):
        row = cases[cases["情境"] == name].iloc[0]
        assert row["最大分量的人數"] == left(small, np.zeros(w.N, bool), shut)[0]


def test_removal_summary(small):
    table, notes = removal_summary(small)
    curves = removal(small)[0]
    assert table[["對象", "順序"]].values.tolist() == [[TARGET[k], o] for k in "PE" for o in ORDERS] and len(notes) == 2
    for target, order, half, at10, at30 in table.itertuples(index=False):
        g = curves[(curves["對象"] == target) & (curves["順序"] == order)]
        below = g[g["最大分量占人口的比例"] < HALF]["移除的比例"]
        assert (math.isnan(half) and below.empty) or half == below.iloc[0]
        assert at10 == g[np.isclose(g["移除的比例"], 0.1)]["最大分量占人口的比例"].iloc[0] and at30 == g[np.isclose(g["移除的比例"], 0.3)]["最大分量占人口的比例"].iloc[0]


def test_results_are_reproducible_and_cancellable(small):
    again = run(Params(), 400, 3)
    assert cores(again)["P"].tolist() == cores(small)["P"].tolist() and removal(again)[0].equals(removal(small)[0])
    fresh = run(Params(), 400, 3)

    class Stop(Exception):
        pass

    def halt(x):
        raise Stop
    for work, key in ((cores, "cores"), (removal, "removal")):
        with pytest.raises(Stop):
            work(fresh, halt)
        assert not ready(fresh, key)                      # 中止時不留下不完整的結果


@pytest.mark.parametrize("n", [2, 60, 1000])
def test_advanced_pages_draw(n, tmp_path):
    """按需執行的兩頁也必須能在極小的網絡上計算並實際繪製；匯出時只輸出已經算過的。"""
    seed = next(x for x in range(200) if feasible(n, x))
    s = run(Params(), n, seed)
    assert len(export_charts(s, tmp_path)) == 6
    fig = Figure(figsize=(11, 7.6))
    canvas = FigureCanvasAgg(fig)
    for page in EXTRA:
        for theme in (LIGHT, DARK):
            panels = draw_page(fig, page, s, theme)
            canvas.draw()
            assert len(panels) == 4 == len(fig.axes) and all(len(p.table) for p in panels[2:])
    assert len(export_charts(s, tmp_path)) == 8 and (tmp_path / "sminet_cores.png").exists() and (tmp_path / "sminet_removal.png").exists()


def feasible(n, seed):
    from sminet.core.generator import Infeasible, generate
    try:
        generate(Params(), n, seed)
        return True
    except Infeasible:
        return False
