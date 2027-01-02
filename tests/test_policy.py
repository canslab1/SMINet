"""政策情境：每項政策保留的分身點是否符合定義，以及前後比較的指標是否與NetworkX在同一個網絡上直接求得的結果相同。"""
import math
import networkx as nx
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sminet.analysis.session import run
from sminet.charts import DARK, LIGHT, draw_page
from sminet.charts.advanced import ready
from sminet.charts.export import export_charts
from sminet.charts.figures import POLICY
from sminet.charts.policy import ALL, BASE, BY_KEY, COLUMNS, DEFAULT, LEISURE, PICK, POLICIES, context, evaluate, masks, measure, numbered, policies, repeats
from sminet.core.params import CLASS, DEPT, ELDER, REST, TYPE_ZH, Params
from sminet.core.structure import public_capacity, public_count


@pytest.fixture(scope="module")
def small():
    return run(Params(), 1500, 2)


@pytest.fixture(scope="module")
def c(small):
    return context(small)


def keep(small, key, value, turn=0):
    return masks(small, {key: value}, turn)[key]


def test_policies_are_well_formed(small, c):
    assert len(POLICIES) == 14 == len({p.key for p in POLICIES}) and {p.group for p in POLICIES} == {"場所", "個人"} and set(DEFAULT) <= set(BY_KEY)
    assert [TYPE_ZH[k] for k in LEISURE] == ["餐酒館", "社團", "博物館", "運動場館", "溜冰館", "電影院"]
    w = small.world
    for p in POLICIES:
        for value in (p.default, 0.3 if p.percent else 7):
            m = keep(small, p.key, value)
            assert m.dtype == bool and len(m) == len(w.mi) and m[c.root].all(), p.key                  # 沒有任何政策取消根分身點
            assert np.array_equal(m, keep(small, p.key, value)) and p.title(value).startswith(p.name)  # 同一次重複的結果相同
        neutral = 1.0 if p.key == "load" else 0 if p.percent else 10 ** 6                            # 不取消任何分身點的參數值：降載為容量的100%，人數上限為極大值，其餘為0%
        assert keep(small, p.key, neutral).all(), p.key


def test_place_policies(small, c):
    w = small.world
    at, count = lambda places: places[w.me], lambda m: np.bincount(w.me[m], minlength=w.M)
    for key, places in (("school", c.cat == 1), ("work", c.cat == 2), ("open", c.cat == 3), ("leisure", np.isin(c.kind, LEISURE))):
        assert np.array_equal(keep(small, key, 1.0), ~(at(places) & ~c.root)) and (~keep(small, key, 1.0)).any()
        part = keep(small, key, 0.4)
        shut = np.unique(w.me[~part])
        assert places[shut].all() and len(shut) <= round(0.4 * places.sum()) and not part[at(np.isin(np.arange(w.M), shut)) & ~c.root].any()
    assert np.array_equal(keep(small, "dine", 1.0), ~(at(c.kind == REST) & c.rand)) and keep(small, "dine", 1.0)[c.fixed].all()      # 員工照常
    for key, value, limit in (("cap", 20, np.full(w.M, 20)), ("load", 0.5, np.ceil(0.5 * public_capacity(w)))):
        m = keep(small, key, value)
        now, staff = public_count(w) - count(~m), public_count(w) - count(c.rand & at(c.cat == 3))
        where = c.cat == 3
        assert m[~c.rand].all() and (~m).any() and (now[where] <= np.maximum(limit, staff)[where]).all()         # 只取消訪客；取消到上限為止
        assert ((now == np.minimum(public_count(w), np.maximum(limit, staff)))[where]).all() and (count(~m)[~where] == 0).all()


def test_person_policies(small, c):
    w = small.world
    only_root = lambda m: np.unique(w.mi[~m])
    job = c.fixed & (c.kind == DEPT)[w.me]
    m = keep(small, "telework", 0.5)
    assert (~m <= job).all() and len(only_root(m)) == round(0.5 * len(np.unique(w.mi[job]))) and not m[job & np.isin(w.mi, only_root(m))].any()
    m = keep(small, "shift", 0.5)
    assert (~m <= (c.fixed & np.isin(c.kind, (CLASS, DEPT))[w.me])).all() and 0.4 < (~m).sum() / (c.fixed & np.isin(c.kind, (CLASS, DEPT))[w.me]).sum() < 0.6
    m = keep(small, "less", 0.5)
    assert (~m <= c.rand).all() and 0.4 < (~m).sum() / c.rand.sum() < 0.6
    assert np.array_equal(keep(small, "elder", 1.0), ~((w.g == ELDER)[w.mi] & ~c.root))
    assert np.array_equal(keep(small, "lockdown", 1.0), c.root)
    for key in ("isolate", "quarantine"):
        m = keep(small, key, 0.02)
        home = np.unique(w.mi[~m])
        assert not m[np.isin(w.mi, home) & ~c.root].any()                                   # 被選中的人只留根分身點
    rng = np.random.default_rng([0, PICK, [p.key for p in POLICIES].index("quarantine")])
    case = rng.choice(w.N, round(0.02 * w.N), replace=False)
    mates = np.isin(c.home, c.home[case])
    assert np.array_equal(keep(small, "quarantine", 0.02), ~(mates[w.mi] & ~c.root)) and mates.sum() > len(case)      # 個案的同住者一併檢疫


def test_measure_matches_networkx(small, c):
    w, G = small.world, small.graph
    cases = {"all": np.ones(len(w.mi), bool), "school": keep(small, "school", 1.0), "cap": keep(small, "cap", 20), "lockdown": keep(small, "lockdown", 1.0)}
    for name, m in cases.items():
        kept = {(int(i), int(e)) for i, e in zip(w.mi[m], w.me[m])}
        H = nx.Graph()
        H.add_nodes_from(G)
        H.add_edges_from((a, b) for a, b in G.edges() if (a[1], b[1]) in kept)
        P = nx.bipartite.projected_graph(H, [v for v in H if v[0] == "P"])
        d = np.array([P.degree(("P", i)) for i in range(w.N)])
        got = measure(small, m)
        assert got["接觸對數"] == P.number_of_edges() and got["接觸度"].tolist() == d.tolist() and math.isclose(got["平均接觸度"], d.mean()), name
        assert got["接觸度的中位數"] == np.median(d) and math.isclose(got["65歲以上的平均接觸度"], d[w.g == ELDER].mean())
        big = max(sum(1 for v in comp if v[0] == "P") for comp in nx.connected_components(H))
        assert math.isclose(got["最大連通分量占人口的比例"], big / w.N) and got["取消的人次"] == (~m).sum() and got["受影響的人數"] == len(np.unique(w.mi[~m]))
    base = measure(small, cases["all"])
    assert base["接觸對數"] == small.contacts.nnz and base["平均接觸度"] == small.degree.mean() and math.isclose(base["緊密接觸度的平均"], small.close_degree.mean())
    assert math.isclose(base["最大連通分量占人口的比例"], small.topology["最大連通分量占人口比例"]) and math.isclose(measure(small, cases["lockdown"])["平均接觸度"], small.lock_degree.mean())


def test_evaluate(small):
    choice = {"school": 1.0, "cap": 20, "less": 0.5}
    seen = []
    table, degree = evaluate(small, choice, progress=seen.append)
    names = [BASE, "學校停課（100%）", "開放場所人數上限（20人）", "減少隨機造訪（50%）", ALL]
    assert table["情境"].tolist() == names == list(degree) and list(table.columns) == list(COLUMNS) and ready(small, POLICY) and policies(small)[0] is table
    assert seen == sorted(seen) and seen[-1] == 1 and len(seen) == 1 + 4 * repeats(small.world)
    assert numbered(table) == [BASE, *(f"{k}　{n}" for k, n in enumerate(names[1:], 1))]
    base = table.iloc[0]
    assert base["取消的人次"] == 0 and base["接觸對數的減幅"] == 0 and base["接觸對數"] == small.contacts.nnz and math.isnan(base["每取消一人次減少的接觸對數"])
    one = measure(small, masks(small, choice, 0)["school"])                                 # 沒有隨機成分的政策只算一次
    assert table.iloc[1]["接觸對數"] == one["接觸對數"] and degree[names[1]].tolist() == one["接觸度"].tolist()
    runs = [measure(small, masks(small, choice, k)["less"]) for k in range(repeats(small.world))]      # 有隨機成分的政策取數次重複的平均
    assert math.isclose(table.iloc[3]["接觸對數"], np.mean([r["接觸對數"] for r in runs])) and len({r["接觸對數"] for r in runs}) > 1
    both = [measure(small, np.logical_and.reduce(list(masks(small, choice, k).values()))) for k in range(repeats(small.world))]
    assert math.isclose(table.iloc[4]["平均接觸度"], np.mean([r["平均接觸度"] for r in both])) and table.iloc[4]["接觸對數"] <= table["接觸對數"][1:4].min()
    for _, row in table.iloc[1:].iterrows():
        assert math.isclose(row["接觸對數的減幅"], 1 - row["接觸對數"] / base["接觸對數"])
        assert math.isclose(row["每取消一人次減少的接觸對數"], (base["接觸對數"] - row["接觸對數"]) / row["取消的人次"])
    again = evaluate(run(Params(), 1500, 2), choice)[0]
    assert again.equals(table)                                                              # 亂數流固定，結果可以重現
    assert evaluate(small, {"school": 1.0})[0]["情境"].tolist() == names[:2] and evaluate(small, choice, combine=False)[0]["情境"].tolist() == names[:4]


def test_cancel_leaves_no_result_and_default_choice():
    s = run(Params(), 600, 1)

    class Stop(Exception):
        pass

    def halt(x):
        raise Stop
    with pytest.raises(Stop):
        evaluate(s, {"school": 1.0}, progress=halt)
    assert not ready(s, POLICY)
    table = policies(s)[0]                                                                  # 尚未計算時，以預設勾選的政策計算
    assert table["情境"].tolist() == [BASE, *(BY_KEY[k].title(v) for k, v in DEFAULT.items()), ALL] and ready(s, POLICY)
    with pytest.raises(AssertionError):
        evaluate(s, {"沒有這項": 1.0})


@pytest.mark.parametrize("n", [2, 60, 1000])
def test_policy_page_draws(n, tmp_path):
    """極小的網絡也必須能計算並實際繪製；匯出時只輸出已經算過的政策情境。"""
    seed = next(x for x in range(200) if feasible(n, x))
    s = run(Params(), n, seed)
    if n == 60:
        assert len(export_charts(s, tmp_path)) == 6                                         # 尚未計算時不輸出政策情境
    evaluate(s, {p.key: p.default for p in POLICIES})
    fig = Figure(figsize=(11, 7.6))
    canvas = FigureCanvasAgg(fig)
    for theme in (LIGHT, DARK):
        panels = draw_page(fig, POLICY, s, theme)
        canvas.draw()
        assert len(panels) == 4 == len(fig.axes) and all(len(p.table) == 16 for p in panels)
    if n == 60:
        assert len(export_charts(s, tmp_path)) == 7 and (tmp_path / "sminet_policy.png").exists()


def feasible(n, seed):
    from sminet.core.generator import Infeasible, generate
    try:
        generate(Params(), n, seed)
        return True
    except Infeasible:
        return False
