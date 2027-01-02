"""原為科普短文「模型與方法」的繪圖與排版程式。該短文已移除，本檔仍保留，因為論文的數張圖與各圖的共同樣式都使用這裡的函式（見build_paper.py）。

執行：python tools/build_article.py           重新繪製docs/images/article_*.png五張圖
產生PDF的pdf()需要pandoc、XeLaTeX與短文的原稿docs/模型與方法.md；原稿已不存在，因此main()會略過這一步。
"""
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sminet.charts.theme import LIGHT, setup_fonts  # noqa: E402
from sminet.core import relations  # noqa: E402
from sminet.core.generator import generate, pl_pmf, team_pmf  # noqa: E402
from sminet.core.params import BANDS, FW, HOME, IN, NONE, OPEN, OW, RESIDENCE, ROLE_ZH, Params  # noqa: E402
from sminet.core.structure import place_count, public_capacity, public_type, visit_target  # noqa: E402

DOCS = ROOT / "docs"
# 剩餘版面不足所需高度時換頁；網址可在任何字元之後斷行
NEEDSPACE = r"""\newcommand{\Needspace}[1]{\par\penalty-100\begingroup\dimen0=#1\dimen2=\pagegoal\advance\dimen2-\pagetotal
\ifdim\pagetotal>0pt\ifdim\dimen0>\dimen2\vfil\break\fi\fi\endgroup}
\makeatletter\g@addto@macro\UrlBreaks{\do\/\do\-\do\_\do\%\do\=\do\0\do\1\do\2\do\3\do\4\do\5\do\6\do\7\do\8\do\9\do\A\do\B\do\E}\makeatother
"""
IMG = DOCS / "images"
ROOT_C, FIXED_C, _, RANDOM_C = LIGHT.parts                 # 根、固定、隨機分身點的顏色，全文一致
INK, SOFT, GRID = LIGHT.ink, LIGHT.ink2, LIGHT.grid
p = Params()
SHORT = {"一般上班族": "上班族", "外勤業務員": "業務員", "與人同住長者": "同住長者", "照顧與補教人員": "照顧人員"}      # 短文表4所用的角色名稱
PERCENT = FuncFormatter(lambda x, _: f"{100 * x:g}%")       # 對數軸上的小比率也能正確顯示


def save(fig, name):
    """存為docs/images/article_<name>.png。"""
    fig.savefig(IMG / f"article_{name}.png", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def clean(ax, grid="y"):
    """共同的座標軸樣式：只留左、下兩軸與淡色格線。"""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LIGHT.axis)
    ax.tick_params(colors=SOFT, labelsize=9, length=3, color=LIGHT.axis)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_concept():
    """圖1：平日的二分網絡、由此得到的接觸關係，以及禁止外出時的網絡。"""
    who = {"爸爸": 0, "媽媽": 1.35, "女兒": 2.7, "業務員": 4.05, "獨居老人": 5.6}
    top = {"家庭": 0.3, "班級": 1.75, "公司\n部門": 3.05, "業務員\n的家": 4.45, "老人\n的家": 5.75}
    low = {"餐廳": 2.1, "商店": 4.35}
    root = [("爸爸", "家庭"), ("媽媽", "家庭"), ("女兒", "家庭"), ("業務員", "業務員\n的家"), ("獨居老人", "老人\n的家")]
    fixed = [("爸爸", "公司\n部門"), ("業務員", "公司\n部門"), ("女兒", "班級")]
    W, H = 0.9, 0.365                                     # 場所的方框一律同大，足以容納「業務員的家」
    rand = [("媽媽", "餐廳"), ("業務員", "餐廳"), ("女兒", "商店"), ("業務員", "商店"), ("獨居老人", "商店")]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 3.9), gridspec_kw=dict(width_ratios=(1.25, 0.85, 1.25), wspace=0.05))

    def person(ax, x, y, name):
        ax.text(x, y, name, ha="center", va="center", fontsize=9.5, color="white", zorder=4, bbox=dict(boxstyle="round,pad=0.42,rounding_size=0.9", fc=INK, ec="white", lw=1.4))

    def bipartite(ax, full):
        for i, e in root:
            ax.plot([who[i], top[e]], [0, 1], color=ROOT_C, lw=2.6, zorder=1)
        if full:
            for i, e in fixed:
                ax.plot([who[i], top[e]], [0, 1], color=FIXED_C, lw=2.2, zorder=1)
            for i, e in rand:
                ax.plot([who[i], low[e]], [0, -1], color=RANDOM_C, lw=2, ls=(0, (4, 2)), zorder=1)
        for q, y in ((top, 1), (low, -1)):
            for e, x in q.items():
                on = full or "家" in e
                ax.add_patch(Rectangle((x - W / 2, y - H / 2), W, H, fc="white", ec=INK if on else "#d0d0d0", lw=1.1, zorder=2.5))
                ax.text(x, y, e, ha="center", va="center", fontsize=9.5, color=INK if on else "#b5b5b5", zorder=3, linespacing=1.15)
        for i, x in who.items():
            person(ax, x, 0, i)
        ax.set_xlim(-0.55, 6.5)
        ax.set_ylim(-1.25, 1.35)
        ax.axis("off")
    bipartite(axes[0], True)
    bipartite(axes[2], False)
    ax = axes[1]
    at = {"爸爸": (0, 1), "媽媽": (-1.15, 0.2), "女兒": (-0.7, -0.95), "業務員": (1.15, 0.2), "獨居老人": (0.75, -0.95)}
    close = [("爸爸", "媽媽"), ("爸爸", "女兒"), ("媽媽", "女兒"), ("爸爸", "業務員")]
    casual = [("媽媽", "業務員"), ("女兒", "業務員"), ("女兒", "獨居老人"), ("業務員", "獨居老人")]
    for q, c, ls, w in ((close, ROOT_C, "-", 2.6), (casual, RANDOM_C, (0, (4, 2)), 2)):
        for a, b in q:
            ax.plot(*zip(at[a], at[b]), color=c, ls=ls, lw=w, zorder=1)
    for i, (x, y) in at.items():
        person(ax, x, y, i)
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.25, 1.35)
    ax.axis("off")
    for ax, s in zip(axes, ("(a) 平日的社會分身點", "(b) 由(a)得到的接觸關係", "(c) 全面禁止外出")):
        ax.set_title(s, fontsize=12, color=INK, pad=8)
    line = lambda c, s, ls="-": Line2D([], [], color=c, lw=2.4, ls=ls, label=s)
    mirror = [line(ROOT_C, "根分身點（住處）"), line(FIXED_C, "其他固定分身點"), line(RANDOM_C, "隨機分身點", (0, (4, 2)))]
    opt = dict(loc="upper center", bbox_to_anchor=(0.5, 0.02), frameon=False, fontsize=9.5, columnspacing=1.4, handlelength=1.8)
    axes[0].legend(handles=mirror, ncol=3, **opt)
    axes[1].legend(handles=[line(ROOT_C, "緊密接觸"), line(RANDOM_C, "偶然接觸", (0, (4, 2)))], ncol=2, **opt)
    axes[2].legend(handles=mirror[:1], ncol=1, **opt)
    save(fig, "concept")
    flat = lambda s: s.replace("\n", "")
    return ([(k, "人", x, 0, True) for k, x in who.items()] + [(flat(k), "場所", x, y, "家" in k) for q, y in ((top, 1), (low, -1)) for k, x in q.items()],
            [(i, flat(e), s, s == "根分身點") for q, s in ((root, "根分身點"), (fixed, "其他固定分身點"), (rand, "隨機分身點")) for i, e in q],
            [(k, *v) for k, v in at.items()], [(*x, s) for q, s in ((close, "緊密接觸"), (casual, "偶然接觸")) for x in q])


def fig_flow():
    """圖2：生成一個網絡的八個步驟。"""
    steps = [("年齡與機構", "抽年齡；少數人住進\n長照或矯正機關"), ("就學與住宿", "決定學生、學制、\n住宿與補習"), ("家庭", "依戶量分布成戶；\n每戶至少一名成年人"), ("班級與照顧單元", "編班、編組，並選出\n教師與照顧人員"),
             ("開放場所", "抽容量、型別\n與職位數"), ("自家經營者", "保母、商店與工作室\n設在經營者家中"), ("部門與職位", "產生部門，依剩餘\n職位分派工作"), ("外出與隨機造訪", "決定誰出門、去幾處；\n人多的場所更吸引人")]
    fig, ax = plt.subplots(figsize=(12, 3.9))
    for n, (t, s) in enumerate(steps):
        x, y = (n % 4) * 3, 1.9 * (1 - n // 4)
        c = RANDOM_C if n == 7 else FIXED_C if n > 2 else ROOT_C
        ax.add_patch(FancyBboxPatch((x, y), 2.45, 1.3, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=c, lw=1.8))
        ax.scatter(x + 0.27, y + 1.02, s=260, color=c, zorder=3)
        ax.text(x + 0.27, y + 1.01, str(n + 1), color="white", ha="center", va="center", fontsize=10.5, fontweight="bold", zorder=4)
        ax.text(x + 0.52, y + 1.02, t, fontsize=12, color=INK, va="center")
        ax.text(x + 0.14, y + 0.42, s, fontsize=9.8, color=SOFT, va="center", linespacing=1.5)
        if n % 4 < 3:
            ax.annotate("", (x + 2.97, y + 0.65), (x + 2.5, y + 0.65), arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=1.4))
    ax.plot([10.2, 10.2, 1.2, 1.2], [1.86, 1.62, 1.62, 1.55], color=SOFT, lw=1.4)
    ax.annotate("", (1.2, 1.34), (1.2, 1.62), arrowprops=dict(arrowstyle="-|>", color=SOFT, lw=1.4))
    ax.set_xlim(-0.1, 11.6)
    ax.set_ylim(-0.1, 3.3)
    ax.axis("off")
    save(fig, "flow")


def small_network(population=240, seed=3):
    """小型網絡與其最大連通群體中各節點的座標；人的鍵為("P", 編號)，場所為("E", 編號)。"""
    import networkx as nx
    w, _ = generate(p, population, seed)
    G = nx.Graph()
    G.add_edges_from((("P", int(i)), ("E", int(e))) for i, e in zip(w.mi, w.me))
    giant = max(nx.connected_components(G), key=len)
    return w, nx.spring_layout(G.subgraph(giant), seed=4, k=0.11, iterations=250)


def place_kinds(w):
    """場所的四種類別：[(名稱, 顏色, 是否屬於該類), …]。"""
    kap = public_type(w)
    return (("家庭、宿舍與機構", ROOT_C, np.isin(w.s, RESIDENCE) & (w.t == NONE)), ("學校與職場", FIXED_C, ~np.isin(w.s, RESIDENCE) & (kap < OPEN[0])),
            ("開放場所", RANDOM_C, w.s >= OPEN[0]), ("兼營業的家庭", "#6a4ce2", w.t != NONE))


def fig_network(population=240, seed=3):
    """圖3：一個小型網絡的實際樣貌。"""
    w, at = small_network(population, seed)
    n = place_count(w)
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    for i, e, l in zip(w.mi, w.me, w.ml):
        a, b = ("P", int(i)), ("E", int(e))
        if a in at:
            ax.plot(*zip(at[a], at[b]), color=ROOT_C if l == 0 else FIXED_C if l < 3 else RANDOM_C, lw=0.7, alpha=0.55, zorder=1)
    nodes = []
    for lab, c, m in place_kinds(w):
        x = [e for e in np.flatnonzero(m) if ("E", int(e)) in at]
        q = np.array([at["E", int(e)] for e in x])
        ax.scatter(q[:, 0], q[:, 1], s=14 + 5 * n[x], marker="s", color=c, edgecolor="white", lw=0.7, zorder=3, label=lab)
        nodes += [("場所", e, lab, *at["E", int(e)], n[e]) for e in x]
    q = np.array([v for k, v in at.items() if k[0] == "P"])
    ax.scatter(q[:, 0], q[:, 1], s=9, color=INK, edgecolor="white", lw=0.3, zorder=2, label="人")
    ax.axis("off")
    h = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.03), ncol=5, frameon=False, fontsize=10, handletextpad=0.3, columnspacing=1.6)
    for x in h.legend_handles:
        x.set_sizes([46])
    save(fig, "network")
    print("圖3：", population, "人，畫出", len(q), "人；最大場所", n[[e for k, e in at if k == "E"]].max(), "人")
    return nodes + [("人", k[1], ROLE_ZH[w.r[k[1]]], *v, None) for k, v in at.items() if k[0] == "P"], \
        [(i, e, l, "根分身點" if l == 0 else "其他固定分身點" if l < 3 else "隨機分身點") for i, e, l in zip(w.mi, w.me, w.ml) if ("P", int(i)) in at]


def fig_inputs():
    """圖4：輸入模型的四個分布。"""
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6), gridspec_kw=dict(hspace=0.52, wspace=0.22))
    a, b, c, d = axes.flat
    bar = dict(color=ROOT_C, width=0.78)
    x = np.array(p.age_w) / sum(p.age_w)
    a.bar(range(14), x, **bar)
    a.set_xticks(range(14), [s.replace("-", "–") for s in BANDS], rotation=45, ha="right", rotation_mode="anchor")
    b.bar(range(1, 10), np.array(p.hh_w) / 100, **bar)
    b.set_xticks(range(1, 10), [*map(str, range(1, 9)), "9以上"])
    t = team_pmf(p)
    c.bar(range(1, len(t) + 1), t, **bar)
    c.set_yscale("log")
    c.set_ylim(5e-3, 1)
    k = np.arange(p.c_min, p.c_max + 1)
    d.plot(k, pl_pmf(p.beta, p.c_min, p.c_max)[::-1].cumsum()[::-1], color=ROOT_C, lw=2.2)
    d.set_xscale("log")
    d.set_yscale("log")
    d.xaxis.set_major_formatter(ScalarFormatter())
    for ax, title, xl, yl in ((a, "(a) 年齡", "歲", "占人口"), (b, "(b) 家庭人數", "人", "占家庭"), (c, "(c) 部門規模（對數縱軸）", "職位數", "占部門"), (d, "(d) 開放場所的一日容量（對數軸）", "容量（人次）", "容量不小於橫軸者")):
        clean(ax)
        ax.set_title(title, fontsize=11.5, loc="left", color=INK)
        ax.set_xlabel(xl, fontsize=9.5, color=SOFT)
        ax.set_ylabel(yl, fontsize=9.5, color=SOFT)
        ax.yaxis.set_major_formatter(PERCENT)
    c.yaxis.set_minor_formatter(NullFormatter())
    save(fig, "inputs")


def measure(seed, population=10_000):
    """圖5所用的一個網絡：(造訪場所數的比率, 三種接觸人數, 開放場所容量, 角色)。"""
    w, _ = generate(p, population, seed)
    W = relations.contacts(w)
    d = relations.contact_degree(W)
    near = relations.contact_degree(relations.split_contacts(W, relations.acquaintance(w))[0])
    home = relations.contact_degree(relations.contacts(relations.lockdown(w)))
    adult = (w.g >= 3) & (w.r != IN)
    return [(np.minimum(visit_target(w)[adult], 4) == j).mean() for j in range(5)], (d, near, home), public_capacity(w)[public_type(w) >= OPEN[0]], w.r


def fig_validation(networks=400):
    """圖5：輸出與調查、理論分布的比較，以及接觸人數的分布。"""
    with Pool() as pool:
        visits, deg, cap, roles = zip(*pool.map(measure, range(networks), chunksize=4))
    role = [[z[0][r == k] for z, r in zip(deg, roles)] for k in range(len(ROLE_ZH))]
    everyone = sum(len(r) for r in roles)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), gridspec_kw=dict(hspace=0.4, wspace=0.3))
    a, b, c, e = axes.flat
    v = np.mean(visits, 0)
    v = [v[0], v[1], v[2:].sum(), *v[2:]]
    survey = [(0.266,) * 2, (0.535,) * 2, (0.199,) * 2, (0.062, 0.150), (0.038, 0.088), (0.011, 0.049)]
    y = np.arange(6)
    a.bar(y - 0.2, v, 0.36, color=ROOT_C, label="模型")
    for j, (lo, hi) in zip(y, survey):
        if lo == hi:
            a.bar(j + 0.2, hi, 0.36, color=LIGHT.place, label="2022年調查" if j == 0 else None)
        else:
            a.bar(j + 0.2, hi - lo, 0.36, bottom=lo, color="#d5d5d5", edgecolor=LIGHT.place, lw=1, label="調查的可能範圍" if j == 3 else None)
    a.set_xticks(y, ["0", "1", "2以上", "2", "3", "4以上"])
    a.axvline(2.5, color=LIGHT.axis, lw=0.8, ls=":")
    a.legend(frameon=False, fontsize=9)
    C = np.sort(np.concatenate(cap))
    k = np.arange(p.c_min, p.c_max + 1)
    b.plot(k, pl_pmf(p.beta, p.c_min, p.c_max)[::-1].cumsum()[::-1], color=RANDOM_C, lw=2, label="理論分布")
    b.plot(C, 1 - np.arange(len(C)) / len(C), color=ROOT_C, lw=0, marker=".", ms=4, label="生成的場所", rasterized=True)
    b.legend(frameon=False, fontsize=9, loc="upper right")
    for q, lab, col, ls in ((0, "全部接觸", RANDOM_C, "-"), (1, "緊密接觸", ROOT_C, "-"), (2, "禁止外出時", INK, "-")):
        x = np.sort(np.concatenate([z[q] for z in deg]))
        x = x[x > 0]
        c.plot(x, (len(x) - np.arange(len(x))) / everyone, color=col, lw=2.2, ls=ls, label=lab)
    c.legend(frameon=False, fontsize=9, loc="lower left")
    for ax in (b, c):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(ScalarFormatter())
    order = sorted(range(len(ROLE_ZH)), key=lambda r: np.median(np.concatenate(role[r])))
    for j, r in enumerate(order):
        x = np.concatenate(role[r])
        lo, mid, hi = np.percentile(x, (25, 50, 75))
        e.plot([lo, hi], [j, j], color="#a9cbf3", lw=6, solid_capstyle="round", zorder=2)
        e.scatter(mid, j, s=42, color=ROOT_C, edgecolor="white", lw=1.2, zorder=3)
    e.set_yticks(range(len(order)), [SHORT.get(ROLE_ZH[r], ROLE_ZH[r]) for r in order])
    e.set_xscale("symlog", linthresh=1)
    e.set_xlim(-0.1, 300)
    e.set_xticks([0, 1, 10, 100])
    e.xaxis.set_major_formatter(ScalarFormatter())
    for ax, title, xl, yl, g in ((a, "(a) 15歲以上當天造訪的場所數", "住處以外的場所數", "占15歲以上人口", "y"), (b, "(b) 開放場所的容量", "容量（人次）", "容量不小於橫軸者", "both"),
                                 (c, "(c) 接觸人數", "接觸人數", "接觸人數不小於橫軸者", "both"), (e, "(d) 各角色的接觸人數", "接觸人數（點為中位數，橫條為中間50%）", "", "x")):
        clean(ax, g)
        ax.set_title(title, fontsize=11.5, loc="left", color=INK)
        ax.set_xlabel(xl, fontsize=9.5, color=SOFT)
        ax.set_ylabel(yl, fontsize=9.5, color=SOFT)
    for ax in (a, b, c):
        ax.yaxis.set_major_formatter(PERCENT)
    save(fig, "validation")
    print("圖5(a)模型：", np.round(100 * np.array(v), 1), "業務員中位數", np.median(np.concatenate(role[FW])), "自家經營者", np.median(np.concatenate(role[OW])), "HOME", HOME)


def pdf(font="Heiti TC"):
    """由Markdown產生PDF。"""
    text = (DOCS / "模型與方法.md").read_text("utf-8")
    title, text = re.match(r"# (.+?)\n(.*)", text, re.S).groups()
    room = lambda m: f"\n\\Needspace{{{m[0].count(chr(10) + '|') + 4}\\baselineskip}}\n\n{m[0]}"      # 表格與其說明不跨頁
    text = re.sub(r"\*\*表\d.*?\n\n(?:\|.*\n)+", room, text)
    head = f'---\ntitle: "{title}"\n---\n'
    tex = "\\usepackage{url}\n\\linespread{1.3}\n\\XeTeXlinebreaklocale \"zh\"\n\\XeTeXlinebreakskip = 0pt plus 1pt\n\\usepackage{float}\n\\floatplacement{figure}{H}\n\n" + NEEDSPACE
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "s.md").write_text(head + text, "utf-8")
        (Path(d) / "h.tex").write_text(tex, "utf-8")
        subprocess.run(["pandoc", f"{d}/s.md", "-f", "markdown-implicit_figures+autolink_bare_uris", "-o", str(DOCS / "模型與方法.pdf"), "--pdf-engine=xelatex", "--shift-heading-level-by=-1", "--resource-path", str(DOCS),
                        "-H", f"{d}/h.tex", "-V", f"CJKmainfont={font}", "-V", "geometry:a4paper,margin=2.2cm", "-V", "fontsize=11pt", "-V", "colorlinks=true"], check=True)
    print(DOCS / "模型與方法.pdf")


def main():
    """繪製全部圖；短文的原稿存在時才產生PDF。"""
    setup_fonts()
    if "pdf" not in sys.argv[1:]:
        for f in (fig_concept, fig_flow, fig_network, fig_inputs, fig_validation):
            f()
    if (DOCS / "模型與方法.md").exists():
        pdf()


if __name__ == "__main__":
    main()
