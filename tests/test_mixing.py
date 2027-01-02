"""混合型態與摘要表：年齡別接觸矩陣、接觸的場合、場所類別的連結與兩張摘要表，都與逐一列舉每個場所每一對成員的結果比對。"""
import math
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sminet.analysis.session import run
from sminet.charts import DARK, LIGHT, PAGES, draw_page
from sminet.charts.mixing import KINDS, age_mixing, place_mixing, setting_contacts, settings
from sminet.charts.projection import build
from sminet.charts.summary import place_table, role_table
from sminet.core.params import BANDS, BUSINESS_ZH, CATEGORY, CATEGORY_ZH, NONE, ROLE_ZH, TYPE_ZH, Params


@pytest.fixture(scope="module")
def pairs(session):
    """對照用：{(i, j): [四類場合的共同場所數]}，i<j。營業家庭的同住者之間屬於家庭類，其餘依營業別的類別。"""
    w, out = session.world, {}
    assert (w.t != NONE).sum() >= 5                       # 樣本中須有營業家庭，才檢驗得到兩種場合的區分
    for e in range(w.M):
        for a, b in combinations(np.flatnonzero(w.me == e).tolist(), 2):
            both_live = w.ml[a] == 0 and w.ml[b] == 0
            c = CATEGORY[w.s[e]] if w.t[e] == NONE else 0 if both_live else CATEGORY[w.t[e]]
            out.setdefault(tuple(sorted((int(w.mi[a]), int(w.mi[b])))), [0] * len(CATEGORY_ZH))[c] += 1
    return out


def entries(A):
    A = A.tocoo()
    return {(int(i), int(j)): int(v) for i, j, v in zip(A.row, A.col, A.data)}


def known(session):
    return set(entries(session.known))


def test_settings_split_every_shared_place(session, pairs):
    parts = setting_contacts(session.world)
    for c, A in enumerate(parts):
        assert entries(A) == {k: v[c] for k, v in pairs.items() if v[c]}
    assert entries(sum(parts)) == entries(session.contacts) == {k: sum(v) for k, v in pairs.items()}
    assert any(v[0] and v[3] for v in pairs.values())     # 有些人對同時屬於家庭類與開放場所，例如家庭餐廳的同住者與顧客


def test_settings_table(session, pairs):
    df, K = settings(session), known(session)
    assert df["場合"].tolist() == list(CATEGORY_ZH)
    for c, row in enumerate(df.itertuples(index=False)):
        here = [k for k, v in pairs.items() if v[c]]
        close = sum(k in K for k in here)
        want = (len(here), len(here) / len(pairs), close, len(here) - close, sum(1 for k in here if sum(pairs[k]) == pairs[k][c]), sum(pairs[k][c] for k in here))
        assert np.allclose(row[1:], want)
    assert df["只來自這一類的對數"].sum() < len(pairs) < df["接觸對數"].sum()


def test_age_mixing(session, pairs):
    (M, n), g, K = age_mixing(session), session.world.g, known(session)
    assert list(M) == list(KINDS) and n.tolist() == np.bincount(g, minlength=len(BANDS)).tolist()
    want = {k: np.zeros((len(BANDS),) * 2) for k in KINDS}
    for i, j in pairs:
        for name in (KINDS[0], KINDS[1] if (i, j) in K else KINDS[2]):
            want[name][g[i], g[j]] += 1
            want[name][g[j], g[i]] += 1
    for name in KINDS:
        assert np.allclose(M[name], want[name] / np.maximum(n, 1)[:, None])
        assert np.allclose(M[name] * n[:, None], (M[name] * n[:, None]).T)                    # 兩個方向的接觸人次相等
    assert np.allclose(M[KINDS[1]] + M[KINDS[2]], M[KINDS[0]])
    for name, d in zip(KINDS, (session.degree, session.close_degree, session.casual_degree)):
        assert np.allclose(M[name].sum(1), np.bincount(g, weights=d, minlength=len(BANDS)) / np.maximum(n, 1))


def test_place_mixing(session):
    (M, n, detail), pr, w = place_mixing(session), build(session, "E"), session.world
    cat = np.array(CATEGORY)[w.s]
    assert n.tolist() == np.bincount(cat, minlength=4).tolist() and n.sum() == w.M
    for k, name in enumerate(CATEGORY_ZH):
        assert math.isclose(M[k].sum(), pr.stats[f"　{name}的平均度"]) and math.isclose(M[k].sum(), pr.degree[cat == k].mean())
    assert np.allclose(M * n[:, None], (M * n[:, None]).T)
    Y = pr.weight.tocoo()
    want = {}
    for a, b in zip(w.s[Y.row].tolist(), w.s[Y.col].tolist()):
        for x, y in {(a, b), (b, a)}:
            want[(TYPE_ZH[x], TYPE_ZH[y])] = want.get((TYPE_ZH[x], TYPE_ZH[y]), 0) + 1
    assert {(a, b): v for a, b, v, _ in detail.itertuples(index=False)} == want
    for name, g in detail.groupby("場所型別"):
        assert math.isclose(g["平均每個場所的相鄰數"].sum(), pr.degree[w.s == TYPE_ZH.index(name)].mean())


def test_role_table(session):
    df, w, d = role_table(session), session.world, session.degree
    assert df["角色"].tolist() == [*ROLE_ZH, "全體"] and df["人數"].tolist() == [*np.bincount(w.r, minlength=len(ROLE_ZH)), w.N]
    last, st = df.iloc[-1], df.iloc[1]                    # 全體，以及學生
    assert last["接觸度的平均"] == d.mean() and last["接觸度的最大值"] == d.max() and last["超級節點人數"] == len(session.supers) and last["占人口的比例"] == 1
    m = w.r == 1
    assert math.isclose(st["當天外出的比例"], w.o[m].mean()) and math.isclose(st["固定分身點數的平均"], session.fixed[m].mean())
    assert st["接觸度的中位數"] == np.median(d[m]) and math.isclose(st["接觸度的第90百分位"], np.percentile(d[m], 90))
    assert math.isclose(st["緊密接觸度的平均"] + st["偶然接觸度的平均"], st["接觸度的平均"])
    assert df["超級節點人數"][:-1].sum() == len(session.supers) and math.isclose(df["占人口的比例"][:-1].sum(), 1)


def test_place_table(session):
    df, w, n = place_table(session), session.world, session.count
    pr = build(session, "E")
    assert df["場所型別"].iloc[-1] == "全部場所" and df["場所數"][:-1].sum() == df["場所數"].iloc[-1] == w.M
    assert set(df["場所型別"][:-1]) <= set(TYPE_ZH) | set(BUSINESS_ZH.values()) and "居家托育" not in set(df["場所型別"])
    last = df.iloc[-1]
    assert math.isclose(last["人數的平均"], n.mean()) and last["無人的場所數"] == (n == 0).sum() and math.isclose(last["相鄰場所數的平均"], pr.degree.mean())
    assert math.isclose(last["固定成員的平均"] + last["訪客的平均"], last["人數的平均"]) and last["額滿的場所數"] == (n == w.C).sum()
    home = df[df["場所型別"] == "家庭"].iloc[0]
    m = (w.s == 0) & (w.t == NONE)
    assert home["場所數"] == m.sum() and home["平均滿載率"] == 1 and home["訪客的平均"] == 0 and home["容量的中位數"] == np.median(w.C[m])
    shops = df[df["類別"].str.contains("兼營業")]
    assert shops["場所數"].sum() == (w.t != NONE).sum()


@pytest.mark.parametrize("n", [60, 1000])
def test_mixing_page_draws(n):
    """熱圖帶有色條，必須實際繪製才驗得到排版；同一個圖形重畫數次，與介面切換外觀時相同。"""
    s = run(Params(), n, 1)
    fig = Figure(figsize=(11, 7.6))
    canvas = FigureCanvasAgg(fig)
    for theme in (LIGHT, DARK, LIGHT):
        panels = draw_page(fig, "mixing", s, theme)
        canvas.draw()
        assert len(panels) == 6 and len(fig.axes) == 10 and all(len(p.table) and p.points for p in panels)
    assert list(PAGES)[-1] == "mixing" and isinstance(panels[0].table, pd.DataFrame) and panels[0].table.shape == (len(BANDS), len(BANDS) + 1)


@pytest.mark.parametrize("side", "PE")
def test_degree_heterogeneity(session, side):
    pr = build(session, side)
    d = pr.degree.astype(float)
    assert math.isclose(pr.stats["度的變異係數"], d.std() / d.mean()) and math.isclose(pr.stats["度的異質性 ⟨d²⟩/⟨d⟩"], (d ** 2).mean() / d.mean())
