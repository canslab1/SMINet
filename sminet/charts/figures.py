"""網絡圖表：六頁共34張，生成網絡後自動繪製；前四頁是驗證圖表，第五頁呈現混合型態，第六頁呈現網絡結構。

另有兩頁進階分析各4張（k-核分解與移除節點分析）與一頁政策情境4張，由使用者啟動後才計算；以及關係圖分頁所用的度分布。每張圖同時回傳數據表與滑鼠提示點。
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter
from ..core.generator import dtn_pmf, pl_pmf
from ..core.params import (BANDS, BUSINESS, BUSINESS_ZH, CATEGORY, CATEGORY_ZH, CH, CRAM, DAYCARE, DC, DEPT, DORM, EL, FW, HOME, IN, JAIL, LTC, NONE, NR, NU, NURSERY, OPEN, ROLE_ZH, SITTER, ST, TYPE_ZH, WK)
from ..core.structure import kmax, place_name, public_capacity, public_count, public_type, resident_count, visit_target
from ..analysis.graph import sample_clustering
from .advanced import HALF, ORDERS, TARGET, core_by_degree, core_summary, cores, inner, removal, removal_summary, repeats
from .mixing import KINDS, age_mixing, place_mixing, settings
from .policy import numbered, policies
from .projection import SIDES, assortativity
from .topology import component_sizes, distance_table, graphs, neighbour_degree, place_clustering, uncorrelated, weight_table

PAGES = {"degree": "度分布驗證", "people": "人口與場所驗證", "mechanism": "機制驗證", "contact": "接觸結構", "mixing": "混合型態", "structure": "網絡結構"}
EXTRA = {"cores": "k-核分解", "removal": "移除節點分析"}      # 進階分析：不自動繪製，結果由advanced計算後才畫
POLICY = "policy"                                          # 政策情境：同樣不自動繪製，結果由policy計算後才畫
MANY = 10                                                  # 政策情境的列數超過此數時，縱軸只標編號
MAX_POINTS = 1500       # 散布圖最多繪製的點數；超過時隨機抽樣並於副標題註明


@dataclass
class Panel:
    """一張圖的成果：標題、座標軸、對應的數據表，以及供滑鼠提示使用的點。"""
    title: str
    ax: object
    table: pd.DataFrame
    points: list = field(default_factory=list)      # [(x陣列, y陣列, 提示文字串列)]


# ---------------- 共用繪圖元件 ----------------
def _style(ax, t, title, sub, xlabel, ylabel, grid="y"):
    """套用共同樣式：標題、副標題、軸名與格線。"""
    ax.set_facecolor(t.surface)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t.axis)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=t.ink2, labelsize=8.5, length=3, width=0.8, which="major")
    ax.tick_params(length=0, which="minor")
    ax.grid(True, axis=grid, color=t.grid, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=t.ink2, fontsize=9)
    ax.set_ylabel(ylabel, color=t.ink2, fontsize=9)
    ax.set_title(title, loc="left", color=t.ink, fontsize=11, fontweight=600, pad=22)
    ax.text(0, 1.025, sub, transform=ax.transAxes, color=t.ink2, fontsize=8.5, va="bottom").set_in_layout(False)


def _legend(ax, t, **kw):
    """無框圖例，文字採次要墨色。"""
    lg = ax.legend(frameon=False, fontsize=8.5, labelcolor=t.ink2, handlelength=1.4, **kw)
    return lg


def _plain_log(ax, which):
    """將指定的軸改為對數刻度，刻度以一般數字顯示，不用科學記號。"""
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    for a in which:
        axis = ax.xaxis if a == "x" else ax.yaxis
        (ax.set_xscale if a == "x" else ax.set_yscale)("log")
        axis.set_major_formatter(fmt)
        axis.set_minor_formatter(NullFormatter())


def _ccdf(x):
    """互補累積分布：回傳(相異值, Pr(X≥值))。"""
    v, c = np.unique(x, return_counts=True)
    return v, c[::-1].cumsum()[::-1] / c.sum()


def _p(v):
    """將適合度p值轉為副標題文字。"""
    return "樣本不足，不檢定" if v is None or np.isnan(v) else f"卡方p={v:.3f}"


def _bars_vs_theory(ax, t, labels, obs, theory, theory_name):
    """長條為生成結果，橫線為理論或官方值。"""
    x, half = np.arange(len(labels)), 0.29 if len(labels) > 5 else 0.14
    bars = ax.bar(x, obs, width=2 * half, color=t.series[0], zorder=2)
    line = ax.hlines(theory, x - 1.4 * half, x + 1.4 * half, color=t.ink, linewidth=1.8, zorder=3)
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, max(np.max(obs), np.max(theory)) * 1.22)
    if len(labels) <= 5:
        ax.set_xlim(-0.7, len(labels) - 0.3)
    ax.legend([bars, line], ["生成結果", theory_name], frameon=False, fontsize=8.5, labelcolor=t.ink2, handlelength=1.4, loc="upper right", ncols=2)
    return [(x, obs, [f"{str(a)}：生成{b:.2%}，{theory_name}{c:.2%}" for a, b, c in zip(labels, obs, theory)])]


# ---------------- 第一頁：度分布 ----------------
def _fixed(ax, s, t):
    """檢驗G-08：上班族的固定分身點數與D-12離散化截斷常態的比較。只取外出者，因未外出者的f恆為1（G-10）。"""
    p, w = s.params, s.world
    lo, hi = p.f_lo[WK], p.f_hi[WK]
    ks = np.arange(lo, hi + 1)
    sel = (w.r == WK) & (w.o == 1)
    n = max(1, int(sel.sum()))
    obs = np.bincount(s.fixed[sel], minlength=hi + 1)[lo:] / n
    th = dtn_pmf(p.mu[WK], p.sd[WK], lo, hi)
    title = "固定分身點數：一般上班族"
    _style(ax, t, title, f"離散化截斷常態DTN({p.mu[WK]:g}, {p.sd[WK]:g})，當天外出者{n:,}人，{_p(s.pvalues.get('固定數_WK'))}", "固定分身點數（含家庭）", "人數比例")
    pts = _bars_vs_theory(ax, t, ks, obs, th, "理論")
    return Panel(title, ax, pd.DataFrame({"固定分身點數": ks, "生成比例": obs, "理論比例": th}), pts)


def _visits(ax, s, t):
    """檢驗G-11：外出者造訪場所數與D-11截斷冪次律的比較。理論線依各(角色, 固定數)的人數加權，因為各組的上下界不同。"""
    p, w = s.params, s.world
    z, go = visit_target(w), w.o == 1
    title, rows, pts = "外出者的造訪場所數：互補累積分布", [], []
    _style(ax, t, title, "截斷冪次律，由1起算；含職場、班級與安親補習班，不含根分身點", "造訪場所數 z", "Pr(Z ≥ z)", "both")
    low = 1.0
    for name, sel, c in (("其他角色", (w.r != FW) & go, t.series[0]), ("外勤業務員", (w.r == FW) & go, t.series[1])):
        if not sel.any():
            continue
        v, y = _ccdf(z[sel])
        kinds = {*zip(w.r[sel].tolist(), s.fixed[sel].tolist())}
        top = max(f - 1 + kmax(p, r, f) for r, f in kinds)
        x, th = np.arange(1, top + 1), np.zeros(top)
        for r, f in kinds:
            lo, hi, g = max(1, f - 1), f - 1 + kmax(p, r, f), int((sel & (w.r == r) & (s.fixed == f)).sum())
            q = np.r_[np.zeros(lo - 1), pl_pmf(p.alpha[r], lo, hi)]
            th[:hi] += g * q[::-1].cumsum()[::-1]
        th /= sel.sum()
        ax.plot(x, th, color=c, linewidth=1.6, alpha=0.75, label=f"{name}：理論", zorder=2)
        ax.plot(v, y, "o", color=c, markersize=5.5, markeredgecolor=t.surface, markeredgewidth=0.8, label=f"{name}：生成", zorder=3)
        pts.append((v, y, [f"{name} z≥{a}：生成{b:.3%}，理論{th[a - 1]:.3%}" for a, b in zip(v, y)]))
        rows += [(name, int(a), b, th[a - 1]) for a, b in zip(v, y)]
        low = min(low, y.min())
    _plain_log(ax, "xy")
    ax.set_ylim(low * 0.4, 1.6)
    _legend(ax, t, loc="lower left")
    return Panel(title, ax, pd.DataFrame(rows, columns=["群體", "z", "生成Pr(Z≥z)", "理論Pr(Z≥z)"]), pts)


def _capacity(ax, s, t):
    """檢驗G-09與T-17：開放場所的對外容量與D-11截斷冪次律的比較；家庭商店以對外容量計入。"""
    p, w = s.params, s.world
    C = public_capacity(w)[public_type(w) >= OPEN[0]]
    v, y = _ccdf(C)
    x = np.arange(p.c_min, p.c_max + 1)
    th = pl_pmf(p.beta, p.c_min, p.c_max)[::-1].cumsum()[::-1]
    title = "開放場所容量：互補累積分布"
    _style(ax, t, title, f"截斷冪次律PL({p.beta:g}; {p.c_min}, {p.c_max:,})，{len(C):,}個場所，{_p(s.pvalues.get('場所容量'))}", "一日容納人數 C", "Pr(C ≥ c)", "both")
    ax.plot(x, th, color=t.ink2, linewidth=1.6, label="理論", zorder=2)
    ax.plot(v, y, "o", color=t.series[0], markersize=4.5, markeredgecolor=t.surface, markeredgewidth=0.6, label="生成結果", zorder=3)
    _plain_log(ax, "xy")
    ax.set_ylim(0.4 / len(C), 1.6)
    _legend(ax, t, loc="lower left")
    return Panel(title, ax, pd.DataFrame({"容量": v, "生成Pr(C≥c)": y, "理論Pr(C≥c)": th[v - p.c_min]}),
                 [(v, y, [f"C≥{a:,}：生成{b:.2%}，理論{th[a - p.c_min]:.2%}" for a, b in zip(v, y)])])


def _contact(ax, s, t):
    """呈現D-08與D-09：全部、緊密與偶然接觸度的分布，並標出超級節點的門檻。"""
    title, rows, pts = "接觸度：互補累積分布", [], []
    cut = int(s.degree[s.supers].min()) if len(s.supers) else 0
    _style(ax, t, title, f"占全人口的比例；平均{s.degree.mean():.1f}人，最大{s.degree.max():,}人", "接觸度 d", "Pr(D ≥ d)", "both")
    for name, d, c in (("全部接觸", s.degree, t.ink), ("緊密接觸（熟識）", s.close_degree, t.series[0]),
                       ("偶然接觸", s.casual_degree, t.series[1])):
        if not (d > 0).any():
            continue
        v, y = _ccdf(d[d > 0])
        y = y * (d > 0).mean()                            # 三條線都以全人口為分母，才能互相比較
        ax.plot(v, y, color=c, linewidth=2, label=name, zorder=3)
        pts.append((v, y, [f"{name} d≥{a:,}：{b:.2%}" for a, b in zip(v, y)]))
        rows += [(name, int(a), b) for a, b in zip(v, y)]
    _plain_log(ax, "xy")
    if cut:
        ax.axvline(cut, color=t.ink2, linewidth=1.3, linestyle=(0, (5, 3)), zorder=1)
        ax.annotate(f"超級節點門檻 {cut:,}人 ", (cut, 0.9), color=t.ink2, fontsize=8.5, ha="right", va="top")
    _legend(ax, t, loc="lower left")
    return Panel(title, ax, pd.DataFrame(rows, columns=["類別", "d", "Pr(D≥d)"]), pts)


# ---------------- 第二頁：人口與場所 ----------------
def _age(ax, s, t):
    """檢驗G-01：年齡組比例與官方統計的比較。"""
    obs = np.bincount(s.world.g, minlength=14) / s.world.N
    th = np.array(s.params.age_w) / sum(s.params.age_w)
    title = "年齡結構"
    _style(ax, t, title, f"對照戶籍與人力資源統計，{_p(s.pvalues.get('年齡組'))}", "年齡組（歲）", "人口比例")
    pts = _bars_vs_theory(ax, t, BANDS, obs, th, "官方")
    ax.tick_params(axis="x", labelsize=7.5, rotation=60)
    return Panel(title, ax, pd.DataFrame({"年齡組": BANDS, "生成比例": obs, "官方比例": th}), pts)


def _household(ax, s, t):
    """檢驗G-02：家庭規模與官方統計的比較。戶內人數即以該處為根分身點的人數。"""
    w = s.world
    size = resident_count(w)[w.s == HOME]
    top = len(s.params.hh_w)                              # 最大戶內人數；預設為9，代表9人以上
    obs = np.bincount(size, minlength=top + 1)[1:] / len(size)
    th = np.array(s.params.hh_w) / sum(s.params.hh_w)
    lab = [*map(str, range(1, top)), f"{top}+"]
    title = "家庭規模"
    _style(ax, t, title, f"對照家庭收支調查第28表，{len(size):,}戶，{_p(s.pvalues.get('家庭規模'))}", "戶內人數", "家庭比例")
    pts = _bars_vs_theory(ax, t, lab, obs, th, "官方")
    return Panel(title, ax, pd.DataFrame({"戶內人數": lab, "生成比例": obs, "官方比例": th}), pts)


def _team(ax, s, t):
    """檢驗D-13與T-10：以職位數加權的部門規模級距占比，應等於官方占比。"""
    p, w = s.params, s.world
    q = public_capacity(w)[public_type(w) == DEPT] - p.dept_guest      # 部門規模；含居家工作室
    obs = np.array([q[(q >= lo) & (q <= hi)].sum() for lo, hi in p.team_rng]) / max(1, q.sum())
    th = np.array(p.team_w) / sum(p.team_w)
    lab = [f"{lo}人" if lo == hi else f"{lo}–{hi}人" for lo, hi in p.team_rng]
    title = "部門規模（以職位數加權）"
    _style(ax, t, title, f"對照人力資源調查表21；平均每部門{q.mean():.2f}人" if len(q) else "無部門", "部門規模", "職位比例")
    pts = _bars_vs_theory(ax, t, lab, obs, th, "官方")
    return Panel(title, ax, pd.DataFrame({"部門規模": lab, "生成比例": obs, "官方比例": th}), pts)


def _roles(ax, s, t):
    """呈現G-04至G-07所得的角色人數。"""
    n = np.bincount(s.world.r, minlength=NR)
    o = np.argsort(n)
    y = np.arange(NR)
    title = "角色組成"
    _style(ax, t, title, f"人口共{s.world.N:,}人", "人數", "", "x")
    ax.barh(y, n[o], height=0.58, color=t.series[0], zorder=2)
    ax.set_yticks(y, [ROLE_ZH[r] for r in o])
    for a, b in zip(y, n[o]):
        ax.text(b, a, f" {b:,}", color=t.ink2, fontsize=8.5, va="center")
    ax.set_xlim(0, n.max() * 1.15)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    return Panel(title, ax, pd.DataFrame({"角色": [ROLE_ZH[r] for r in o[::-1]], "人數": n[o[::-1]], "比例": n[o[::-1]] / s.world.N}),
                 [(n[o], y, [f"{ROLE_ZH[r]}：{n[r]:,}人（{n[r] / s.world.N:.1%}）" for r in o])])


def _outing(ax, s, t):
    """檢驗G-10：各角色的外出比例與設定值π(r,g)的比較。"""
    p, w, title = s.params, s.world, "各角色當天外出的比例"
    y = np.arange(NR)[::-1]
    obs = np.array([w.o[w.r == r].mean() if (w.r == r).any() else np.nan for r in range(NR)])
    th = np.array([np.mean([p.outing(r, g) for g in w.g[w.r == r]]) if (w.r == r).any() else np.nan for r in range(NR)])
    adult = (w.g >= 3) & (w.r != IN)                      # 調查對象不含機構住民
    _style(ax, t, title, f"15歲以上共{w.o[adult].mean():.1%}；調查為73.4%–76.2%", "外出比例", "", "x")
    bars = ax.barh(y, obs, height=0.58, color=t.series[0], zorder=2)
    line = ax.vlines(th, y - 0.4, y + 0.4, color=t.ink, linewidth=1.8, zorder=3)
    ax.set_yticks(y, ROLE_ZH)
    ax.set_xlim(0, 1.03)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend([bars, line], ["生成結果", "設定值"], frameon=False, fontsize=8.5, labelcolor=t.ink2, handlelength=1.4, ncols=2, loc="upper center", bbox_to_anchor=(0.4, -0.17))
    return Panel(title, ax, pd.DataFrame({"角色": ROLE_ZH, "生成外出率": obs, "設定外出率": th}),
                 [(obs, y, [f"{r}：生成{a:.1%}，設定{b:.1%}" for r, a, b in zip(ROLE_ZH, obs, th)])])


# 交通部111年調查附表15，換算為家庭以外造訪場所數。旅次含回程，故2個以上只能得到範圍：
# 下限假設每次造訪後都先回家，上限假設連續造訪後才回家。
SURVEY = (("0", 0.266, 0.266), ("1", 0.535, 0.535), ("2", 0.062, 0.150), ("3", 0.038, 0.088), ("4以上", 0.011, 0.049))


def _survey(ax, s, t):
    """將造訪場所數z與交通部調查對照（README表5）；此為外部效度的比較，不是對條文的檢驗。"""
    w, title = s.world, "當天造訪場所數：與官方調查對照"
    z = np.minimum(visit_target(w)[(w.g >= 3) & (w.r != IN)], 4)
    obs = np.bincount(z, minlength=5) / max(1, len(z))
    x, lo, hi = np.arange(5), np.array([a[1] for a in SURVEY]), np.array([a[2] for a in SURVEY])
    lab = [a[0] for a in SURVEY]
    _style(ax, t, title, "15歲以上；調查以旅次計，2個以上只有範圍（直線）", "根分身點以外的造訪場所數", "人口比例")
    bars = ax.bar(x, obs, width=0.42, color=t.series[0], zorder=2)
    rng = ax.vlines(x[2:], lo[2:], hi[2:], color=t.ink, linewidth=2.4, zorder=3)
    ax.hlines(lo[:2], x[:2] - 0.3, x[:2] + 0.3, color=t.ink, linewidth=1.8, zorder=3)
    ax.set_xticks(x, lab)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, max(obs.max(), hi.max()) * 1.22)
    ax.legend([bars, rng], ["生成結果", "交通部調查"], frameon=False, fontsize=8.5, labelcolor=t.ink2, handlelength=1.4, loc="upper right", ncols=2)
    say = [f"{a:.1%}" if a == b else f"{a:.1%}–{b:.1%}" for a, b in zip(lo, hi)]
    return Panel(title, ax, pd.DataFrame({"造訪場所數": lab, "生成比例": obs, "調查下限": lo, "調查上限": hi}),
                 [(x, obs, [f"{a}個：生成{b:.1%}，調查{c}" for a, b, c in zip(lab, obs, say)])])


# ---------------- 第三頁：機制 ----------------
def attachment_kernel(trace, params, bins=14, max_events=6000):
    """偏好依附核的實測值：各人數區間的「被選次數／Σ(可行場所數/Z)」，在規範成立時其期望值為(n+δ)^γ。"""
    ev = trace[::max(1, len(trace) // max_events)]
    top = max(int(v.max()) for v, _ in ev)
    edge = np.unique(np.round(np.geomspace(1, top + 1, bins)).astype(int))
    edge = np.r_[0, edge] if edge[0] > 0 else edge
    hit, exp, wt = np.zeros(len(edge)), np.zeros(len(edge)), np.zeros(len(edge))
    for v, c in ev:
        a = (v + float(params.delta)) ** float(params.gamma)      # 與G-12相同，先轉為浮點數
        z = a.sum()
        b = np.searchsorted(edge, v, side="right") - 1
        exp += np.bincount(b, minlength=len(edge)) / z
        wt += np.bincount(b, v, minlength=len(edge)) / z
        hit[np.searchsorted(edge, c, side="right") - 1] += 1
    ok = hit >= 10
    return wt[ok] / exp[ok], hit[ok] / exp[ok], hit[ok].astype(int)


def _places(ax, s, t):
    """檢驗G-01、G-04與G-05：居住於家庭以外、托育、日照與課後班的人口比例，與參數推得的期望值比較；預設參數多由官方統計換算（README第3.4節）。"""
    p, w, title = s.params, s.world, "家庭、學校與職場的廣義場所"
    lev = np.array([np.array(q) / sum(q) for q in p.level_w])
    band = np.bincount(w.g, minlength=14) / w.N          # 以實際抽得的年齡結構計算期望值，只檢驗各場所本身的比率
    free = band * (1 - np.array(p.ltc_p) - np.array(p.jail_p))
    pupil = (free * np.array(p.stu_p))[:len(lev)]
    out = np.array([p.outing(ST, b) for b in range(len(lev))])      # 安親補習班的機率以當天外出者為準
    kid, old = np.isin(w.r, (CH, NU)).mean(), np.isin(w.r, (EL, DC)).mean()
    rows = ((DORM, float(pupil @ lev[:, 4]) * p.dorm_p), (LTC, float(band @ np.array(p.ltc_p))), (JAIL, float(band @ np.array(p.jail_p))),
            (CRAM, float((pupil * out) @ (lev @ np.array(p.cram_p)))), (NURSERY, kid * p.nursery_p), (SITTER, kid * p.sitter_p), (DAYCARE, old * p.daycare_p))
    user = np.isin(w.r, (ST, NU, DC, IN))                 # 使用者；不含照顧與補教人員、自家經營者
    kap = np.where((w.t[w.me] != NONE) & (w.ml == 0), HOME, public_type(w)[w.me])      # 營業家庭的同住者不是使用者
    obs = np.array([len(np.unique(w.mi[(kap == c) & user[w.mi]])) / w.N for c, _ in rows])
    th = np.array([v for _, v in rows])
    lab, y = [TYPE_ZH[c] for c, _ in rows], np.arange(len(rows))[::-1]
    _style(ax, t, title, "使用者占人口的比例；安親補習班只計當天外出者", "人口比例", "", "x")
    bars = ax.barh(y, obs, height=0.58, color=t.series[0], zorder=2)
    line = ax.vlines(th, y - 0.4, y + 0.4, color=t.ink, linewidth=1.8, zorder=3)
    ax.set_yticks(y, lab)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_xlim(0, max(obs.max(), th.max()) * 1.12)
    ax.legend([bars, line], ["生成結果", "依參數之期望值"], frameon=False, fontsize=8.5, labelcolor=t.ink2, handlelength=1.4, loc="lower right")
    return Panel(title, ax, pd.DataFrame({"場所": lab, "生成比例": obs, "依參數之期望值": th}), [(obs, y, [f"{a}：生成{b:.2%}，期望值{c:.2%}" for a, b, c in zip(lab, obs, th)])])


def _lock(ax, s, t):
    """呈現D-15與T-16：平日與緊急狀態的接觸度分布；後者等於同住人數減1。"""
    title, rows, pts = "緊急狀態：只留根分身點時的接觸度", [], []
    _style(ax, t, title, f"平均由{s.degree.mean():.1f}人降為{s.lock_degree.mean():.1f}人；禁止外出時只接觸同住者", "接觸度 d", "Pr(D ≥ d)", "both")
    for name, d, c in (("平日", s.degree, t.series[0]), ("緊急狀態", s.lock_degree, t.series[1])):
        if not (d > 0).any():
            continue
        v, y = _ccdf(d[d > 0])
        y = y * (d > 0).mean()
        ax.plot(v, y, color=c, linewidth=2, label=name, zorder=3)
        pts.append((v, y, [f"{name} d≥{a:,}：{b:.2%}" for a, b in zip(v, y)]))
        rows += [(name, int(a), b) for a, b in zip(v, y)]
    _plain_log(ax, "xy")
    _legend(ax, t, loc="lower left")
    return Panel(title, ax, pd.DataFrame(rows, columns=["狀態", "d", "Pr(D≥d)"]), pts)


def _attach(ax, s, t):
    """檢驗G-12：由選擇歷程反推的吸引力，應落在(n+δ)^γ上。"""
    p, title = s.params, "偏好依附：吸引力與已有人數"
    e = s.estimates.get("gamma")
    _style(ax, t, title, f"估計γ={e[0]:.3f}±{e[1]:.3f}（設定值{p.gamma:g}）" if e else "由檔案載入的網絡沒有選擇歷程，無法檢驗", "場所已有的對外人數 n + δ", "實測吸引力", "both")
    if not s.trace:
        return Panel(title, ax, pd.DataFrame({"說明": ["重新生成網絡後才有此圖"]}))
    x, y, h = attachment_kernel(s.trace, p)
    if not len(x):
        return Panel(title, ax, pd.DataFrame({"說明": ["人口過少，選擇次數不足以估計"]}))
    g = np.geomspace(p.delta, max(x.max(), 1) + p.delta, 60)
    ax.plot(g, g ** p.gamma, color=t.ink2, linewidth=1.6, label="理論 (n+δ)^γ", zorder=2)
    ax.plot(x + p.delta, y, "o", color=t.series[0], markersize=7, markeredgecolor=t.surface, markeredgewidth=1.2, label="實測", zorder=3)
    _plain_log(ax, "xy")
    _legend(ax, t, loc="upper left")
    return Panel(title, ax, pd.DataFrame({"平均已有人數": x, "實測吸引力": y, "理論吸引力": (x + p.delta) ** p.gamma, "被選次數": h}),
                 [(x + p.delta, y, [f"平均{a:.1f}人：實測{b:.2f}，理論{(a + p.delta) ** p.gamma:.2f}（{c:,}次選擇）" for a, b, c in zip(x, y, h)])])


def _occupancy(ax, s, t):
    """檢驗A-16：每個開放場所的人數都不超過容量；家庭商店以對外人數與對外容量計，兩者的差與總數相同。"""
    w, title = s.world, "場所人數與一日容量"
    n, C = public_count(w), public_capacity(w)
    e = np.flatnonzero(public_type(w) >= OPEN[0])
    full = float((n[e] == C[e]).mean())
    note = ""
    if len(e) > MAX_POINTS:
        e = np.sort(np.random.default_rng(0).choice(e, MAX_POINTS, replace=False))
        note = f"（抽樣{MAX_POINTS:,}個）"
    _style(ax, t, title, f"A-16：任一場所均不超過虛線；{full:.0%}的開放場所額滿{note}", "一日容納人數 C", "連結人數 n", "both")
    lim = np.array([C[e].min(), C[e].max()])
    ax.plot(lim, lim, color=t.ink2, linewidth=1.5, linestyle=(0, (5, 3)), label="容量上限 n = C", zorder=2)
    home = w.t[e] != NONE
    for name, m, c in (("獨立場所", ~home, t.series[0]), ("家庭商店", home, t.series[1])):
        ax.plot(C[e][m], np.maximum(n[e][m], 0.8), "o", color=c, markersize=4.5, alpha=0.6, markeredgewidth=0, label=name, zorder=3)
    _plain_log(ax, "xy")
    _legend(ax, t, loc="upper left")
    return Panel(title, ax, pd.DataFrame({"場所": e, "名稱": [place_name(w, x) for x in e], "對外容量": C[e], "對外人數": n[e]}),
                 [(C[e], np.maximum(n[e], 0.8), [f"{place_name(w, x)} E{x}：{n[x]:,}／{C[x]:,}人" for x in e])])


def _cutoff(ax, s, t):
    """檢驗A-15與D-05：各角色隨機分身點數的最大值不超過k^max。"""
    p, w, title = s.params, s.world, "資源截斷：隨機分身點數與上限"
    y = np.arange(NR)[::-1]
    top = [max(kmax(p, r, f) for f in range(p.f_lo[r], p.f_hi[r] + 1)) for r in range(NR)]
    mean = [w.k[w.r == r].mean() if (w.r == r).any() else np.nan for r in range(NR)]
    big = [int(w.k[w.r == r].max()) if (w.r == r).any() else 0 for r in range(NR)]
    _style(ax, t, title, "A-15：觀察到的最大值不超過每日資源預算推得的上限", "隨機分身點數", "", "x")
    ax.hlines(y, 0, top, color=t.grid, linewidth=6, zorder=1)
    ax.plot(top, y, "|", color=t.ink, markersize=15, markeredgewidth=2, label="上限 k_max", zorder=3)
    ax.plot(big, y, "o", color=t.series[0], markersize=8, markeredgecolor=t.surface, markeredgewidth=1.5, label="觀察最大值", zorder=4)
    ax.plot(mean, y, "D", color=t.series[1], markersize=6.5, markeredgecolor=t.surface, markeredgewidth=1.2, label="平均值", zorder=4)
    ax.set_yticks(y, ROLE_ZH)
    ax.set_xlim(0, max(top) * 1.06)
    _legend(ax, t, loc="lower right")
    return Panel(title, ax, pd.DataFrame({"角色": ROLE_ZH, "平均值": mean, "觀察最大值": big, "上限": top}),
                 [(np.array(big), y, [f"{a}：平均{b:.2f}，最大{c}，上限{d}" for a, b, c, d in zip(ROLE_ZH, mean, big, top)])])


def time_shares(s):
    """各角色平均一天的時間配置（根、第一固定、第二固定、隨機）。"""
    w = s.world
    kind = np.minimum(w.ml, 3)
    X = np.zeros((NR, 4))
    np.add.at(X, (w.r[w.mi], kind), s.share)
    return X / np.maximum(1, np.bincount(w.r, minlength=NR))[:, None]


def _time(ax, s, t):
    """呈現D-04與T-02：各角色一天的時間如何分配給各類分身點。"""
    X, title = time_shares(s), "一天的時間如何分配"
    y, left, pts = np.arange(NR)[::-1], np.zeros(NR), []
    names = ("根分身點", "第一固定", "第二固定", "隨機")
    _style(ax, t, title, "T-02：每人的份額總和恰為1天；圖為各角色平均", "占一天的比例", "", "x")
    for j, n in enumerate(names):
        ax.barh(y, X[:, j], left=left, height=0.58, color=t.parts[j], edgecolor=t.surface, linewidth=1.5, label=n, zorder=2)
        pts.append((left + X[:, j] / 2, y, [f"{r}・{n}：{v:.1%}（{v * 24:.1f}小時）" for r, v in zip(ROLE_ZH, X[:, j])]))
        left = left + X[:, j]
    ax.set_yticks(y, ROLE_ZH)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, fontsize=8.5, labelcolor=t.ink2, handlelength=1, ncols=4, loc="upper center", bbox_to_anchor=(0.45, -0.17), columnspacing=1.2)
    return Panel(title, ax, pd.DataFrame(X, columns=names).assign(合計=X.sum(1)).rename_axis("角色").set_axis(ROLE_ZH).reset_index(names="角色"), pts)


# ---------------- 第四頁：接觸結構 ----------------
def _by_role(ax, s, t):
    """呈現D-09：各角色接觸度的百分位數。"""
    w, title = s.world, "各角色的接觸度"
    y = np.arange(NR)[::-1]
    Q = np.array([np.percentile(s.degree[w.r == r], [10, 50, 90, 99]) if (w.r == r).any() else [np.nan] * 4 for r in range(NR)])
    _style(ax, t, title, "粗線為第10至90百分位，圓點為中位數，短線為第99百分位", "接觸度（人／天）", "", "x")
    ax.hlines(y, Q[:, 0], Q[:, 2], color=t.series[0], linewidth=5, alpha=0.35, zorder=2)
    ax.plot(Q[:, 1], y, "o", color=t.series[0], markersize=8, markeredgecolor=t.surface, markeredgewidth=1.5, zorder=4)
    ax.plot(Q[:, 3], y, "|", color=t.ink, markersize=12, markeredgewidth=1.8, zorder=3)
    ax.set_yticks(y, ROLE_ZH)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    return Panel(title, ax, pd.DataFrame(Q, columns=["P10", "P50", "P90", "P99"]).assign(角色=ROLE_ZH)[["角色", "P10", "P50", "P90", "P99"]],
                 [(Q[:, 1], y, [f"{r}：中位數{q[1]:.0f}，P10–P90 {q[0]:.0f}–{q[2]:.0f}，P99 {q[3]:.0f}" for r, q in zip(ROLE_ZH, Q)])])


def _super(ax, s, t):
    """呈現D-09：各角色占人口與占超級節點的比例。"""
    w, title = s.world, "超級節點由哪些角色組成"
    pop = np.bincount(w.r, minlength=NR) / w.N
    sup = np.bincount(w.r[s.supers], minlength=NR) / max(1, len(s.supers))
    y, h = np.arange(NR)[::-1], 0.36
    _style(ax, t, title, f"接觸度最高的{s.params.eps_super:.0%}，共{len(s.supers):,}人；橘色長於藍色者較容易成為超級節點", "占比", "", "x")
    ax.barh(y + h / 2 + 0.02, pop, height=h, color=t.series[0], label="占全體人口", zorder=2)
    ax.barh(y - h / 2 - 0.02, sup, height=h, color=t.series[1], label="占超級節點", zorder=2)
    ax.set_yticks(y, ROLE_ZH)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _legend(ax, t, loc="lower right")
    lift = np.divide(sup, pop, out=np.full(NR, np.nan), where=pop > 0)
    tip = [f"{r}：占人口{a:.1%}，占超級節點{b:.1%}，倍數{c:.1f}" for r, a, b, c in zip(ROLE_ZH, pop, sup, lift)]
    return Panel(title, ax, pd.DataFrame({"角色": ROLE_ZH, "占人口": pop, "占超級節點": sup, "倍數": lift}),
                 [(pop, y + h / 2, tip), (sup, y - h / 2, tip)])


def _biggest(ax, s, t):
    """呈現接觸度與所到最大場所人數的關係，說明接觸度主要由場所大小決定。"""
    w, title = s.world, "接觸度與所到最大場所的人數"
    big = np.zeros(w.N, int)
    np.maximum.at(big, w.mi, s.count[w.me])
    i = np.arange(w.N)
    note = ""
    if w.N > MAX_POINTS:
        i = np.sort(np.random.default_rng(0).choice(w.N, MAX_POINTS, replace=False))
        note = f"；抽樣{MAX_POINTS:,}人"
    r = np.corrcoef(np.log(big), np.log(np.maximum(s.degree, 1)))[0, 1] if w.N > 2 and big.std() > 0 and s.degree.std() > 0 else np.nan
    _style(ax, t, title, f"接觸度主要由場所大小決定，對數相關r={r:.2f}{note}", "所到最大場所的人數", "接觸度", "both")
    for name, m, c, z in (("其他角色", w.r[i] != FW, t.series[0], 3), ("外勤業務員", w.r[i] == FW, t.series[1], 4)):
        ax.plot(big[i][m], np.maximum(s.degree[i][m], 0.8), "o", color=c, markersize=4.5, alpha=0.5 if z == 3 else 0.95, markeredgewidth=0, label=name, zorder=z)
    _plain_log(ax, "xy")
    _legend(ax, t, loc="lower right")
    return Panel(title, ax, pd.DataFrame({"個人": i, "角色": [ROLE_ZH[x] for x in w.r[i]], "最大場所人數": big[i], "接觸度": s.degree[i]}),
                 [(big[i], np.maximum(s.degree[i], 0.8), [f"P{x} {ROLE_ZH[w.r[x]]}：最大場所{big[x]:,}人，接觸{s.degree[x]:,}人" for x in i])])


def _cluster(ax, s, t):
    """呈現接觸圖的群聚係數，並與同密度隨機圖比較。"""
    title = "群聚係數與接觸度"
    i, c = sample_clustering(s.contacts)                 # 與「計算拓撲指標」抽出的人相同，因此兩處的平均一致
    d = s.degree[i]
    dens = s.topology.get("接觸圖密度", float("nan"))
    _style(ax, t, title, f"抽樣{len(i):,}人，平均{c.mean():.3f}；同密度隨機圖的期望值為{dens:.4f}", "接觸度", "群聚係數", "both")
    ax.plot(np.maximum(d, 0.8), c, "o", color=t.series[0], markersize=5, alpha=0.6, markeredgewidth=0, zorder=3)
    _plain_log(ax, "x")
    ax.set_ylim(0, 1.05)
    return Panel(title, ax, pd.DataFrame({"個人": i, "接觸度": d, "群聚係數": c}),
                 [(np.maximum(d, 0.8), c, [f"P{x}：接觸度{a:,}，群聚係數{b:.3f}" for x, a, b in zip(i, d, c)])])


def _business(ax, s, t):
    """呈現D-16與G-13：各種營業家庭平均每戶的同住者、員工或受托幼兒，以及顧客。"""
    w, title = s.world, "營業家庭：平均每戶的人數"
    kinds = [b for b in BUSINESS if (w.t == b).any()]
    if not kinds:
        _style(ax, t, title, "這個網絡沒有營業家庭", "平均每戶人數", "", "x")
        return Panel(title, ax, pd.DataFrame({"說明": ["人口過少，沒有任何家庭兼營業"]}))
    part = [np.bincount(w.me[m], minlength=w.M) for m in (w.ml == 0, (w.ml == 1) | (w.ml == 2), w.ml >= 3)]
    X = np.array([[x[w.t == b].mean() for x in part] for b in kinds])
    n = [int((w.t == b).sum()) for b in kinds]
    y, left, pts = np.arange(len(kinds))[::-1], np.zeros(len(kinds)), []
    names, lab = ("同住者", "員工或受托幼兒", "顧客"), [f"{BUSINESS_ZH[b]}（{c:,}戶）" for b, c in zip(kinds, n)]
    _style(ax, t, title, f"共{sum(n):,}戶，占家庭的{sum(n) / max(1, (w.s == HOME).sum()):.1%}；禁止外出時只剩同住者", "平均每戶人數", "", "x")
    for j, name in enumerate(names):
        ax.barh(y, X[:, j], left=left, height=0.58, color=t.parts[(0, 1, 3)[j]], edgecolor=t.surface, linewidth=1.5, label=name, zorder=2)
        pts.append((left + X[:, j] / 2, y, [f"{a}・{name}：平均{v:.2f}人" for a, v in zip(lab, X[:, j])]))
        left = left + X[:, j]
    ax.set_yticks(y, lab)
    ax.set_xlim(0, left.max() * 1.05)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=t.ink2, handlelength=1, ncols=3, loc="upper center", bbox_to_anchor=(0.45, -0.17), columnspacing=1.2)
    return Panel(title, ax, pd.DataFrame(X, columns=names).assign(戶數=n, 營業別=[BUSINESS_ZH[b] for b in kinds])[["營業別", "戶數", *names]], pts)


def _family(ax, s, t):
    """呈現T-15：營業家庭與一般家庭的同住者，兩者接觸度分布的差異。"""
    w, title, rows, pts = s.world, "營業家庭與一般家庭成員的接觸度", [], []
    root = w.ml == 0
    home, shop = np.zeros(w.N, bool), np.zeros(w.N, bool)
    home[w.mi[root]] = w.s[w.me[root]] == HOME
    shop[w.mi[root]] = w.t[w.me[root]] != NONE
    say = "、".join(f"{a}{np.median(s.degree[m]):.0f}人" for a, m in (("營業家庭", shop), ("一般家庭", home & ~shop)) if m.any())
    _style(ax, t, title, f"中位數：{say}", "接觸度 d", "Pr(D ≥ d)", "both")
    for name, m, c in (("一般家庭", home & ~shop, t.series[0]), ("營業家庭", shop, t.series[1])):
        d = s.degree[m]
        if not (d > 0).any():
            continue
        v, y = _ccdf(d[d > 0])
        y = y * (d > 0).mean()
        ax.plot(v, y, color=c, linewidth=2, label=name, zorder=3)
        pts.append((v, y, [f"{name} d≥{a:,}：{b:.2%}" for a, b in zip(v, y)]))
        rows += [(name, int(a), b) for a, b in zip(v, y)]
    _plain_log(ax, "xy")
    _legend(ax, t, loc="lower left")
    return Panel(title, ax, pd.DataFrame(rows, columns=["家庭", "d", "Pr(D≥d)"]), pts)


# ---------------- 第五頁：混合型態 ----------------
def _heat(ax, t, M, color, annotate=False):
    """熱圖：M[y, x]為格子的值，數值愈大顏色愈深，由底色漸變到color。色階取平方根，讓較小的數值也看得出差異；annotate為真時在格子內標出數值。"""
    top = max(float(M.max()), 1e-9)
    norm = PowerNorm(0.5, vmin=0, vmax=top)
    ax.imshow(M, origin="lower", cmap=LinearSegmentedColormap.from_list("sminet", [t.surface, color]), norm=norm, aspect="auto")
    ax.grid(False)
    bar = ax.figure.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.02, use_gridspec=False)      # 另建格線規格的色條含有高度為0的列，與draw_page的自動排版不相容
    bar.ax.tick_params(colors=t.ink2, labelsize=7.5, length=2, width=0.8)
    bar.outline.set_visible(False)
    if annotate:
        for (y, x), v in np.ndenumerate(M):
            ax.text(x, y, f"{v:.1f}", ha="center", va="center", fontsize=8.5, color=t.surface if norm(v) > 0.55 else t.ink)


def _age_heat(ax, s, t, kind, color):
    """年齡別接觸矩陣的熱圖；kind為mixing.KINDS之一。縱軸為本人的年齡組，橫軸為接觸者的年齡組，每一列就是該年齡組的人所接觸的對象。"""
    M, K, title = age_mixing(s)[0][kind], len(BANDS), f"年齡別接觸矩陣：{kind}"
    _style(ax, t, title, f"平均每人當天接觸的人數；最大{M.max():.1f}人", "接觸者的年齡組", "本人的年齡組", "both")
    _heat(ax, t, M, color)
    ax.set_xticks(range(K), BANDS, rotation=90, fontsize=7)
    ax.set_yticks(range(K), BANDS, fontsize=7)
    a, b = (x.ravel() for x in np.indices((K, K)))
    table = pd.DataFrame(M, columns=[f"接觸者{x}歲" for x in BANDS])
    table.insert(0, "本人的年齡組", BANDS)
    return Panel(title, ax, table, [(b, a, [f"本人{BANDS[i]}歲、接觸者{BANDS[j]}歲：平均{M[i, j]:.2f}人" for i, j in zip(a, b)])])


def _age_all(ax, s, t):
    """呈現D-08：全部接觸的年齡別接觸矩陣。"""
    return _age_heat(ax, s, t, KINDS[0], t.ink)


def _age_close(ax, s, t):
    """呈現D-08：緊密接觸的年齡別接觸矩陣，即熟識者之間的接觸。"""
    return _age_heat(ax, s, t, KINDS[1], t.series[0])


def _age_casual(ax, s, t):
    """呈現D-08：偶然接觸的年齡別接觸矩陣，即非熟識者之間的接觸。"""
    return _age_heat(ax, s, t, KINDS[2], t.series[1])


def _age_degree(ax, s, t):
    """呈現D-09：各年齡組的平均接觸度，分為緊密接觸與偶然接觸；兩者分別是年齡別接觸矩陣各列的和。"""
    (M, n), title = age_mixing(s), "各年齡組的平均接觸度"
    close, casual = M[KINDS[1]].sum(1), M[KINDS[2]].sum(1)
    x = np.arange(len(BANDS))
    _style(ax, t, title, f"全體平均{s.degree.mean():.1f}人", "年齡組", "平均接觸人數")
    ax.bar(x, close, width=0.62, color=t.series[0], edgecolor=t.surface, linewidth=1.5, label=KINDS[1], zorder=2)
    ax.bar(x, casual, width=0.62, bottom=close, color=t.series[1], edgecolor=t.surface, linewidth=1.5, label=KINDS[2], zorder=2)
    ax.set_xticks(x, BANDS, rotation=90, fontsize=7.5)
    ax.set_ylim(0, max(float((close + casual).max()), 1e-9) * 1.22)
    _legend(ax, t, loc="upper right", ncols=2)
    tip = [f"{g}歲（{k:,}人）：緊密{a:.1f}人、偶然{b:.1f}人" for g, k, a, b in zip(BANDS, n, close, casual)]
    return Panel(title, ax, pd.DataFrame({"年齡組": BANDS, "人數": n, KINDS[1]: close, KINDS[2]: casual, "合計": close + casual}),
                 [(x, close / 2, tip), (x, close + casual / 2, tip)])


def _settings(ax, s, t):
    """呈現D-08：接觸發生在哪一類場所。長條為各類的接觸對占全部接觸對的比例；一對接觸可以同時屬於數類，因此各類相加可以超過100%。"""
    df, title, total = settings(s), "接觸的場合", max(1, s.contacts.nnz)
    close, casual = df["緊密接觸"].to_numpy() / total, df["偶然接觸"].to_numpy() / total
    multi = s.contacts.nnz - int(df["只來自這一類的對數"].sum())
    x = np.arange(len(df))
    _style(ax, t, title, f"占全部{s.contacts.nnz:,}對接觸的比例；{multi / total:.2%}的接觸對同時屬於兩類以上", "共同場所的類別", "占接觸對的比例")
    ax.bar(x, close, width=0.5, color=t.series[0], edgecolor=t.surface, linewidth=1.5, label=KINDS[1], zorder=2)
    ax.bar(x, casual, width=0.5, bottom=close, color=t.series[1], edgecolor=t.surface, linewidth=1.5, label=KINDS[2], zorder=2)
    for a, v in zip(x, close + casual):
        ax.annotate(f"{v:.1%}", (a, v), xytext=(0, 3), textcoords="offset points", ha="center", color=t.ink2, fontsize=8.5)
    ax.set_xticks(x, df["場合"])
    ax.set_ylim(0, max(float((close + casual).max()), 1e-9) * 1.2)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _legend(ax, t, loc="upper left")
    tip = [f"{k}：{v:.2%}（緊密{a:,}對、偶然{b:,}對）" for k, v, a, b in zip(df["場合"], close + casual, df["緊密接觸"], df["偶然接觸"])]
    return Panel(title, ax, df, [(x, close + casual, tip)])


def _place_links(ax, s, t):
    """呈現場所類別之間的連結：一個場所平均與幾個各類的場所有共同的人（定義見projection）。數據表為依場所型別的明細。"""
    (M, n, detail), K, title = place_mixing(s), len(CATEGORY_ZH), "場所類別之間的連結"
    _style(ax, t, title, "平均每個場所相鄰的各類場所數；相鄰即當天有共同的人", "相鄰場所的類別", "場所的類別", "both")
    _heat(ax, t, M, t.ink2, annotate=True)
    ax.set_xticks(range(K), CATEGORY_ZH, fontsize=8)
    ax.set_yticks(range(K), [f"{c}\n{k:,}個" for c, k in zip(CATEGORY_ZH, n)], fontsize=8)
    a, b = (x.ravel() for x in np.indices((K, K)))
    return Panel(title, ax, detail, [(b, a, [f"每個{CATEGORY_ZH[i]}的場所平均相鄰{M[i, j]:.2f}個{CATEGORY_ZH[j]}的場所" for i, j in zip(a, b)])])


# ---------------- 第六頁：網絡結構 ----------------
NET = (("P", "o"), ("E", "s"))      # 兩個投影在圖上的標記：人為圓點，場所為方塊，與網絡視圖相同


def _net(t, side):
    """(投影的名稱, 顏色)：接觸關係圖用主要墨色，場所關係圖用場所的中性色。"""
    return SIDES[side][0], t.ink if side == "P" else t.place


def _knn(ax, s, t):
    """呈現兩個投影的度相關：鄰居的平均度隨節點自己的度如何變化。虛線是度不相關時的數值，與節點的度無關。"""
    title, frames, pts, r = "鄰居的平均度", [], [], []
    for side, mark in NET:
        (A, d), (name, c) = graphs(s)[side], _net(t, side)
        df = neighbour_degree(A, d)
        r.append(f"{SIDES[side][1]}{assortativity(A, d):+.3f}")
        frames.append(df.assign(網絡=name))
        if len(df):
            ax.plot(df["平均度"], df["鄰居的平均度"], marker=mark, color=c, markersize=4.5, linewidth=1.6, label=name, zorder=3)
            ax.axhline(uncorrelated(d), color=c, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
            pts.append((df["平均度"].to_numpy(), df["鄰居的平均度"].to_numpy(),
                        [f"{name}　度{a:,}至{b:,}（{n:,}個節點）：鄰居的平均度{v:.1f}" for a, b, n, v in zip(df["度的下界"], df["度的上界"], df["節點數"], df["鄰居的平均度"])]))
    _style(ax, t, title, f"度同配係數：{'、'.join(r)}；虛線為度不相關時的數值", "節點的度 d", "鄰居的平均度", "both")
    if ax.lines:
        _plain_log(ax, "xy")
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))      # 縱軸的範圍不到兩個數量級，只標10的次方會只剩一個刻度
        _legend(ax, t, loc="lower left")
    return Panel(title, ax, pd.concat(frames)[["網絡", "度的下界", "度的上界", "節點數", "平均度", "鄰居的平均度"]], pts)


def _distance(ax, s, t):
    """呈現兩個投影的距離分布：在最大連通分量內抽樣的各對節點相隔幾步；樣本與統計表的平均路徑長度相同。"""
    df, title, h, pts, mean = distance_table(s), "距離分布", 0.38, [], []
    x = df["距離"].to_numpy()
    for j, (side, _) in enumerate(NET):
        name, c = _net(t, side)
        y, n = df[f"{name}的比例"].to_numpy(), int(df[f"{name}的對數"].sum())
        if n:
            mean.append(f"{SIDES[side][1]}平均{(x * y).sum():.2f}步（{n:,}對）")
            ax.bar(x + (j - 0.5) * (h + 0.03), y, width=h, color=c, label=name, zorder=2)
            pts.append((x + (j - 0.5) * (h + 0.03), y, [f"{name}　相隔{a}步：{b:.1%}" for a, b in zip(x, y)]))
    _style(ax, t, title, "；".join(mean) or "樣本不足", "距離（步數）", "占抽樣對數的比例")
    ax.set_xticks(x)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if pts:
        _legend(ax, t, loc="upper right")
    return Panel(title, ax, df, pts)


def _components(ax, s, t):
    """呈現連通分量的大小分布：最大分量以外，各種人數的分量各有幾個。沒有人連結的場所只列在數據表中。"""
    df, title, N = component_sizes(s), "連通分量的大小", s.world.N
    rest = df[df["分量的人數"] > 0].iloc[:-1]
    big, people = int(df["合計人數"].iloc[-1]), int(rest["合計人數"].sum())
    sub = f"最大分量{big:,}人（{big / N:.1%}）" + (f"；其餘{int(rest['分量數'].sum()):,}個共{people:,}人，{rest['其中當天未外出的人數'].sum() / people:.0%}未外出" if people else "；沒有其他分量")
    _style(ax, t, title, sub, "分量的人數（不含最大分量）", "分量數")
    x, y = np.arange(len(rest)), rest["分量數"].to_numpy()
    ax.bar(x, y, width=0.6, color=t.series[0], zorder=2)
    ax.set_xticks(x, rest["分量的人數"])
    tip = [f"{k:,}人的分量：{n:,}個，共{m:,}人，其中{o:,}人當天未外出" for k, n, m, o in zip(rest["分量的人數"], y, rest["合計人數"], rest["其中當天未外出的人數"])]
    return Panel(title, ax, df, [(x, y, tip)] if len(rest) else [])


def _weights(ax, s, t, cap=5):
    """呈現兩個投影的邊權重分布：一對人共有幾個場所，一對場所共有幾個人。權重在cap以上者合併為一組。"""
    df, title, h, pts, mean = weight_table(s), "邊權重的分布", 0.38, [], []
    x = np.arange(cap)
    for j, (side, _) in enumerate(NET):
        (name, c), A = _net(t, side), graphs(s)[side][0]
        y = np.r_[df[f"{name}的比例"].to_numpy(), np.zeros(cap)]
        y = np.r_[y[:cap - 1], y[cap - 1:].sum()]
        if A.nnz:
            mean.append(f"{SIDES[side][5]}平均{A.data.mean():.2f}、最大{int(A.data.max())}")
            ax.bar(x + (j - 0.5) * (h + 0.03), y, width=h, color=c, label=name, zorder=2)
            pts.append((x + (j - 0.5) * (h + 0.03), y, [f"{name}　權重{k}：{v:.3%}" for k, v in zip([*range(1, cap), f"{cap}以上"], y)]))
    _style(ax, t, title, "；".join(mean) or "沒有邊", "權重", "占邊數的比例（對數刻度）")
    ax.set_xticks(x, [*map(str, range(1, cap)), f"{cap}以上"])
    if pts:
        _plain_log(ax, "y")
        _legend(ax, t, loc="upper right")
    return Panel(title, ax, df, pts)


def _category_degree(ax, s, t):
    """呈現場所關係圖中各類場所的度分布：相鄰場所數的互補累積分布，每一類都以該類的全部場所為分母。"""
    d, cat = graphs(s)["E"][1], np.array(CATEGORY)[s.world.s]
    title, rows, pts = "各類場所的相鄰場所數：互補累積分布", [], []
    mean = "、".join(f"{name}{d[cat == k].mean():.1f}" for k, name in enumerate(CATEGORY_ZH) if (cat == k).any())
    _style(ax, t, title, f"平均：{mean}", "相鄰場所數 d", "Pr(D ≥ d)", "both")
    for k, name in enumerate(CATEGORY_ZH):
        x = d[cat == k]
        if (x > 0).any():
            v, y = _ccdf(x[x > 0])
            y = y * (x > 0).mean()
            ax.plot(v, y, color=t.parts[k], linewidth=2, label=name, zorder=3)
            pts.append((v, y, [f"{name} d≥{a:,}：{b:.2%}" for a, b in zip(v, y)]))
            rows += [(name, int(a), b) for a, b in zip(v, y)]
    if ax.lines:
        _plain_log(ax, "xy")
        _legend(ax, t, loc="lower left")
    return Panel(title, ax, pd.DataFrame(rows, columns=["類別", "d", "Pr(D≥d)"]), pts)


def _category_cluster(ax, s, t):
    """呈現場所關係圖的群聚係數：抽樣場所的群聚係數與相鄰場所數的關係，顏色表示場所的類別；樣本與統計表的平均群聚係數相同。"""
    df, title, pts = place_clustering(s), "場所的群聚係數與相鄰場所數", []
    _style(ax, t, title, f"抽樣{len(df):,}個場所，平均{df['群聚係數'].mean():.3f}", "相鄰場所數", "群聚係數", "both")
    for k, name in enumerate(CATEGORY_ZH):
        g = df[df["類別"] == name]
        if len(g):
            x, y = np.maximum(g["相鄰場所數"].to_numpy(), 0.8), g["群聚係數"].to_numpy()
            ax.plot(x, y, "s", color=t.parts[k], markersize=4.5, alpha=0.65, markeredgewidth=0, label=name, zorder=3)
            pts.append((x, y, [f"E{e}　{n}：相鄰{a:,}個場所，群聚係數{b:.3f}" for e, n, a, b in zip(g["場所"], g["型別"], g["相鄰場所數"], y)]))
    _plain_log(ax, "x")
    ax.set_ylim(0, 1.05)
    _legend(ax, t, loc="upper right")
    return Panel(title, ax, df, pts)


# ---------------- 進階分析：k-核分解（按需執行，見advanced） ----------------
def _core_ccdf(ax, s, t):
    """呈現k-核分解：兩個投影的核數分布，即核數不小於k的節點占全部節點的比例。"""
    C, title, rows, pts = cores(s), "核數的分布：互補累積分布", [], []
    _style(ax, t, title, "；".join(f"{SIDES[k][1]}的最大核數{int(C[k].max()):,}" for k, _ in NET), "核數 k", "Pr(核數 ≥ k)", "both")
    for side, _ in NET:
        (name, c), x = _net(t, side), C[side]
        if (x > 0).any():
            v, y = _ccdf(x[x > 0])
            y = y * (x > 0).mean()
            ax.plot(v, y, color=c, linewidth=2, label=name, zorder=3)
            pts.append((v, y, [f"{name} 核數≥{a:,}：{b:.2%}" for a, b in zip(v, y)]))
            rows += [(name, int(a), b) for a, b in zip(v, y)]
    if ax.lines:
        _plain_log(ax, "xy")
        _legend(ax, t, loc="lower left")
    return Panel(title, ax, pd.DataFrame(rows, columns=["網絡", "k", "Pr(核數≥k)"]), pts)


def _core_degree(ax, s, t):
    """呈現核數與度的關係：度相近的節點的平均核數。核數不會超過度（虛線）；曲線變平之處，度再大的節點也不在更深的核心。"""
    title, frames, pts, top = "核數與度", [], [], 1
    rank = core_summary(s)[0].iloc[5]
    _style(ax, t, title, f"等級相關：人{rank.iloc[1]:.3f}、場所{rank.iloc[2]:.3f}；虛線為核數等於度", "節點的度 d", "平均核數", "both")
    for side, mark in NET:
        (name, c), df = _net(t, side), core_by_degree(s, side)
        frames.append(df.assign(網絡=name))
        if len(df):
            top = max(top, df["平均度"].max())
            ax.plot(df["平均度"], df["平均核數"], marker=mark, color=c, markersize=4.5, linewidth=1.6, label=name, zorder=3)
            pts.append((df["平均度"].to_numpy(), df["平均核數"].to_numpy(),
                        [f"{name}　度{a:,}至{b:,}（{n:,}個節點）：平均核數{v:.1f}" for a, b, n, v in zip(df["度的下界"], df["度的上界"], df["節點數"], df["平均核數"])]))
    if ax.lines:
        ax.plot([1, top], [1, top], color=t.ink2, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        _plain_log(ax, "xy")
        _legend(ax, t, loc="upper left")
    return Panel(title, ax, pd.concat(frames)[["網絡", "度的下界", "度的上界", "節點數", "平均度", "平均核數"]], pts)


def _shares(ax, t, names, whole, part, labels):
    """橫向的成對長條：每一類在全體中的比例（藍）與在某個子集中的比例（橘）；回傳滑鼠提示點。"""
    y, h = np.arange(len(names))[::-1], 0.36
    ax.barh(y + h / 2 + 0.02, whole, height=h, color=t.series[0], label=labels[0], zorder=2)
    ax.barh(y - h / 2 - 0.02, part, height=h, color=t.series[1], label=labels[1], zorder=2)
    ax.set_yticks(y, names)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _legend(ax, t, loc="lower right")
    tip = [f"{n}：{labels[0]}{a:.1%}，{labels[1]}{b:.1%}" for n, a, b in zip(names, whole, part)]
    return [(whole, y + h / 2, tip), (part, y - h / 2, tip)]


def _core_roles(ax, s, t):
    """呈現接觸關係圖的最內核由哪些角色組成：各角色占人口與占最內核的比例。"""
    w, who, title = s.world, inner(s, "P"), "最內核由哪些角色組成"
    pop, inn = np.bincount(w.r, minlength=NR) / w.N, np.bincount(w.r[who], minlength=NR) / len(who)
    _style(ax, t, title, f"接觸關係圖的最內核共{len(who):,}人（核數{int(cores(s)['P'].max()):,}）", "占比", "", "x")
    pts = _shares(ax, t, ROLE_ZH, pop, inn, ("占全體人口", "占最內核"))
    return Panel(title, ax, pd.DataFrame({"角色": ROLE_ZH, "占人口": pop, "占最內核": inn, "最內核的人數": np.bincount(w.r[who], minlength=NR)}), pts)


def _core_places(ax, s, t):
    """呈現場所關係圖的最內核由哪些類別的場所組成：各類占全部場所與占最內核的比例。"""
    w, who, title, K = s.world, inner(s, "E"), "最內核由哪些場所組成", len(CATEGORY_ZH)
    cat = np.array(CATEGORY)[w.s]
    all_, inn = np.bincount(cat, minlength=K) / w.M, np.bincount(cat[who], minlength=K) / len(who)
    _style(ax, t, title, f"場所關係圖的最內核共{len(who):,}個場所（核數{int(cores(s)['E'].max()):,}）", "占比", "", "x")
    pts = _shares(ax, t, CATEGORY_ZH, all_, inn, ("占全部場所", "占最內核"))
    return Panel(title, ax, pd.DataFrame({"類別": CATEGORY_ZH, "占全部場所": all_, "占最內核": inn, "最內核的場所數": np.bincount(cat[who], minlength=K)}), pts)


# ---------------- 進階分析：移除節點分析（按需執行，見advanced） ----------------
def _removal_curve(ax, s, t, side):
    """移除人或關閉場所之後，最大連通分量占人口的比例；兩條線分別為由大到小與隨機的順序，橫線為人口的一半。"""
    g = removal(s)[0]
    g = g[g["對象"] == TARGET[side]]
    title, key = f"{TARGET[side]}之後的最大連通分量", "接觸度" if side == "P" else "對外人數"
    half = removal_summary(s)[0]
    half = half[half["對象"] == TARGET[side]]["降到人口一半以下所需的比例"].to_numpy()
    say = lambda v: "範圍內未達" if np.isnan(v) else f"{v:.1%}"
    _style(ax, t, title, f"降到人口一半以下：依{key}{say(half[0])}、隨機{say(half[1])}", "移除的人口比例" if side == "P" else "關閉的場所比例（占可關閉的場所）", "最大分量占人口的比例", "both")
    pts = []
    for order, name, c, ls in ((ORDERS[0], f"依{key}由大到小", t.ink, "-"), (ORDERS[1], f"隨機（{repeats(s.world)}次的平均）", t.ink2, (0, (5, 3)))):
        x, y = (g[g["順序"] == order][k].to_numpy() for k in ("移除的比例", "最大分量占人口的比例"))
        ax.plot(x, y, color=c, linewidth=2, linestyle=ls, label=name, zorder=3)
        pts.append((x, y, [f"{name}　{TARGET[side]}{a:.1%}：最大分量{b:.1%}" for a, b in zip(x, y)]))
    ax.axhline(HALF, color=t.axis, linewidth=1.0, zorder=1)
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _legend(ax, t, loc="upper right" if side == "P" else "lower left")
    return Panel(title, ax, g, pts)


def _remove_people(ax, s, t):
    """呈現移除節點分析：依接觸度由高到低或隨機移除人之後的最大連通分量。"""
    return _removal_curve(ax, s, t, "P")


def _close_places(ax, s, t):
    """呈現移除節點分析：依對外人數由多到少或隨機關閉場所之後的最大連通分量。"""
    return _removal_curve(ax, s, t, "E")


def _closure(ax, s, t, column, title, sub, fmt, percent):
    """分類關閉的五種情境各一條長條，並標出數值；column為情境表的欄名。"""
    cases = removal(s)[1]
    x, y = np.arange(len(cases)), cases[column].to_numpy()
    _style(ax, t, title, sub, "關閉的場所", column)
    ax.bar(x, y, width=0.55, color=t.series[0], zorder=2)
    for a, v in zip(x, y):
        ax.annotate(fmt.format(v), (a, v), xytext=(0, 3), textcoords="offset points", ha="center", color=t.ink2, fontsize=8.5)
    ax.set_xticks(x, ["不關閉", *CATEGORY_ZH[1:], "三類全部"])
    ax.set_ylim(0, max(float(y.max()), 1e-9) * 1.15)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return Panel(title, ax, cases, [(x, y, [f"{n}：{column}{fmt.format(v)}（關閉{k:,}個場所）" for n, v, k in zip(cases["情境"], y, cases["關閉的場所數"])])])


def _closure_giant(ax, s, t):
    """呈現分類關閉的五種情境：最大連通分量占人口的比例。"""
    return _closure(ax, s, t, "最大分量占人口的比例", "分類關閉：最大連通分量", "關閉全部某一類場所之後，仍連在一起的人口比例", "{:.1%}", True)


def _closure_degree(ax, s, t):
    """呈現分類關閉的五種情境：平均接觸度（D-09）。三類全部關閉時只剩同住者與機構內的接觸。"""
    return _closure(ax, s, t, "平均接觸度", "分類關閉：平均接觸度", "關閉全部某一類場所之後，平均每人當天接觸的人數", "{:.1f}", False)


# ---------------- 政策情境（按需執行，見policy） ----------------
def _scenarios(s):
    """(比較表, 各列的名稱, 各列的縱座標)：第一列為不採取措施，其餘各情境依序編號；縱座標由上而下排列。"""
    table = policies(s)[0]
    return table, numbered(table), np.arange(len(table))[::-1]


def _rows(ax, names, y):
    """把各情境標在縱軸上，回傳標籤的字級；情境超過MANY個時只標編號，名稱見比較表。"""
    many = len(y) > MANY
    size = 7 if many else 7.8
    ax.set_yticks(y, [n.split("　")[0] if many else n for n in names], fontsize=size)
    ax.set_ylim(-0.7, len(y) - 0.3)
    return size


def _policy_tradeoff(ax, s, t):
    """呈現各項政策的代價與效果：橫軸為取消的造訪占全部非根分身點的比例，縱軸為接觸對數的減幅；愈靠左上，效率愈高。點旁的數字是情境的編號。"""
    table, names, _ = _scenarios(s)
    title, x, y = "代價與效果", table["取消的人次占非根分身點的比例"].to_numpy(), table["接觸對數的減幅"].to_numpy()
    _style(ax, t, title, "愈靠左上，取消較少的造訪而減少較多的接觸；數字為情境的編號", "取消的人次占非根分身點的比例", "接觸對數的減幅", "both")
    ax.plot(x[1:], y[1:], "o", color=t.series[0], markersize=6, markeredgewidth=0, zorder=3)
    for k in range(1, len(table)):                         # 編號交替標在點的右上與右下，相鄰而重疊的點才分得開
        ax.annotate(str(k), (x[k], y[k]), xytext=(5, 4 if k % 2 else -10), textcoords="offset points", color=t.ink, fontsize=8.5)
    ax.set_xlim(0, max(float(x.max()), 0.01) * 1.12)
    ax.set_ylim(0, max(float(y.max()), 0.01) * 1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return Panel(title, ax, table, [(x[1:], y[1:], [f"{n}：取消{a:.1%}的人次，接觸對數減少{b:.1%}" for n, a, b in zip(names[1:], x[1:], y[1:])])])


def _marks(ax, s, t, title, sub, xlabel, series):
    """各情境一列、每個指標一種標記的點圖，橫軸為對數刻度；series為[(欄名, 圖例, 標記, 顏色), …]。數值為0者無法畫在對數軸上，略去。"""
    table, names, y = _scenarios(s)
    _style(ax, t, title, sub, xlabel, "", "both")
    pts = []
    for column, name, mark, color in series:
        x = table[column].to_numpy()
        ok = x > 0
        ax.plot(x[ok], y[ok], mark, color=color, markersize=5.5, markeredgewidth=0, label=name, zorder=3)
        pts.append((x[ok], y[ok], [f"{n}　{name}：{v:,.1f}" for n, v in zip(np.array(names)[ok], x[ok])]))
    _plain_log(ax, "x")
    _rows(ax, names, y)
    ax.legend(frameon=False, fontsize=8.2, labelcolor=t.ink2, handlelength=1, ncols=len(series), loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, borderaxespad=0.1)
    return Panel(title, ax, table, pts)


def _policy_degree(ax, s, t):
    """呈現各情境的接觸度（D-09）：全體的平均與中位數，以及緊密接觸度的平均。"""
    return _marks(ax, s, t, "接觸度的變化", "", "接觸度（對數刻度）",
                  [("平均接觸度", "平均", "o", t.ink), ("接觸度的中位數", "中位數", "D", t.ink2), ("緊密接觸度的平均", "緊密接觸的平均", "^", t.series[0])])


def _policy_giant(ax, s, t):
    """呈現各情境的最大連通分量占人口的比例：政策能否把網絡打散。"""
    table, names, y = _scenarios(s)
    title, x = "最大連通分量", table["最大連通分量占人口的比例"].to_numpy()
    _style(ax, t, title, "仍連在一起的人口比例", "占人口的比例", "", "x")
    ax.barh(y, x, height=0.62, color=[t.ink2, *[t.series[0]] * (len(x) - 1)], zorder=2)
    size = _rows(ax, names, y)
    for a, b in zip(x, y):
        ax.annotate(f"{a:.1%}", (a, b), xytext=(3, 0), textcoords="offset points", va="center", color=t.ink2, fontsize=size)
    ax.set_xlim(0, 1.16)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return Panel(title, ax, table, [(x, y, [f"{n}：{v:.1%}" for n, v in zip(names, x)])])


def _policy_ages(ax, s, t):
    """呈現各情境下三個年齡層的平均接觸度：政策影響的是哪些人。"""
    return _marks(ax, s, t, "各年齡層的平均接觸度", "", "平均接觸度（對數刻度）",
                  [("未滿15歲的平均接觸度", "未滿15歲", "o", t.parts[1]), ("15至64歲的平均接觸度", "15至64歲", "s", t.parts[2]), ("65歲以上的平均接觸度", "65歲以上", "^", t.parts[3])])


LAYOUT = {"degree": (_fixed, _visits, _capacity, _contact), "people": (_age, _household, _outing, _team, _roles, _survey),
          "mechanism": (_places, _attach, _occupancy, _lock, _cutoff, _time), "contact": (_by_role, _super, _family, _biggest, _cluster, _business),
          "mixing": (_age_all, _age_close, _age_casual, _age_degree, _settings, _place_links),
          "structure": (_knn, _distance, _components, _weights, _category_degree, _category_cluster),
          "cores": (_core_ccdf, _core_degree, _core_roles, _core_places), "removal": (_remove_people, _close_places, _closure_giant, _closure_degree),
          POLICY: (_policy_tradeoff, _policy_degree, _policy_giant, _policy_ages)}


def draw_page(fig, page, session, theme):
    """在matplotlib圖形上繪製一頁圖表（四或六張），回傳Panel串列。"""
    fig.clear()
    fig.set_facecolor(theme.surface)
    axes = fig.subplots(2, len(LAYOUT[page]) // 2)
    out = [f(ax, session, theme) for f, ax in zip(LAYOUT[page], axes.ravel())]
    fig.set_layout_engine("constrained", w_pad=0.18, h_pad=0.16, wspace=0.04, hspace=0.06)
    return out


# ---------------- 關係圖分頁：度分布 ----------------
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
