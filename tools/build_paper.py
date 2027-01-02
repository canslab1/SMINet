"""繪製論文「模型與方法」的全部圖，填入由結果檔產生的表格，並輸出PDF與圖表數據的Excel檔。需要pandoc與XeLaTeX；Word檔由paper_docx.py產生。

執行：python tools/build_paper.py            繪圖、填表並輸出PDF與Excel檔
      python tools/build_paper.py 圖名 ...   只重畫指定的圖，例如overview
      python tools/build_paper.py 文件       只填表並輸出PDF
"""
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import build_article as art  # noqa: E402
from paper_data import export, keep, plain, survival  # noqa: E402
from paper_docx import FIGURE, PAPER, SPACED, TABLE, column_filter, convert  # noqa: E402
from sminet.analysis.graph import sample_clustering, sample_distances  # noqa: E402
from sminet.charts.advanced import FRACTIONS, ORDERS, TARGET, cores, removal  # noqa: E402
from sminet.charts.figures import attachment_kernel  # noqa: E402
from sminet.charts.mixing import settings  # noqa: E402
from sminet.charts.policy import DEFAULT, POLICIES, masks, measure  # noqa: E402
from sminet.charts.projection import assortativity, components, giant, place_links  # noqa: E402
from sminet.charts.theme import LIGHT, setup_fonts  # noqa: E402
from sminet.core import relations  # noqa: E402
from sminet.core.generator import backbone, g_ages, g_students, generate, pl_pmf, team_pmf  # noqa: E402
from sminet.core.params import (BANDS, BUSINESS, CATEGORY, CATEGORY_ZH, CLASS, DEPT, FW, HOME, IN, NONE, NR, OPEN, OW, ROLE_ZH, ST, TE, TYPE_ZH, WK, CG, CH, NU, HM, EL, SE, DC, Params)  # noqa: E402
from sminet.core.structure import fixed_count, kmax, place_count, public_capacity, public_count, public_type, resident_count, visit_target  # noqa: E402

IMG = PAPER / "圖"
BLUE, GREEN, PURPLE, ORANGE = LIGHT.parts
INK, SOFT, GRID, MID = LIGHT.ink, LIGHT.ink2, LIGHT.grid, LIGHT.place
PALE = {BLUE: "#e8f1fc", GREEN: "#e3f6f1", ORANGE: "#fdeee6", PURPLE: "#eeeafc", MID: "#f1f1f1", INK: "#ececec"}
p = Params()
N = 10_000


def save(fig, name):
    """存為docs/論文/圖/<name>.png。"""
    fig.savefig(IMG / f"{name}.png", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


art.save = save
clean, PERCENT = art.clean, art.PERCENT


def results(name):
    """讀取verification目錄中的結果檔。"""
    return json.loads((ROOT / "verification" / f"{name}.json").read_text("utf-8"))


def box(ax, x, y, w, h, title="", text="", color=BLUE, fs=10, ts=8.6, fill=True, gap=0.0):
    """以左下角(x, y)畫一個方框；title置於上方，text置於其下。只有title時置中。"""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06", fc=PALE.get(color, "white") if fill else "white", ec=color, lw=1.5, zorder=2))
    if text:
        ax.text(x + w / 2, y + h - 0.12 - gap, title, ha="center", va="top", fontsize=fs, color=INK, zorder=3)
        ax.text(x + w / 2, y + 0.1, text, ha="center", va="bottom", fontsize=ts, color=SOFT, linespacing=1.45, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.4, zorder=3)


def arrow(ax, a, b, color=SOFT, ls="-", lw=1.4, rad=0.0, style="-|>"):
    """由a指向b的箭號。"""
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=1.5))


def label(ax, title, xl="", yl="", grid="y"):
    """面板標題、軸名稱與共同樣式。"""
    clean(ax, grid)
    ax.set_title(title, fontsize=11, loc="left", color=INK)
    ax.set_xlabel(xl, fontsize=9.3, color=SOFT)
    ax.set_ylabel(yl, fontsize=9.3, color=SOFT)


# ---------------- 由上而下：總覽與流程 ----------------
def fig_concept():
    """圖1：社會分身點的概念（與科普短文共用）。"""
    a, b, c, d = art.fig_concept()
    keep("concept", "作者繪製的示例", ("(a)與(c)的節點", ("名稱", "類別", "橫座標", "縱座標", "保留於(c)"), a), ("(a)與(c)的連線", ("人", "場所", "分身點", "保留於(c)"), b),
         ("(b)的節點", ("名稱", "橫座標", "縱座標"), c), ("(b)的連線", ("人", "另一人", "關係"), d))


def fig_overview():
    """圖2：第0層為輸入與輸出，第1層為五個階段。"""
    fig, ax = plt.subplots(figsize=(13, 5.9))
    box(ax, 0.1, 4.3, 3.3, 1.15, "輸入", "人口數N、亂數種子\n47個參數（官方統計與假設）", MID, 11.5, 9.5)
    box(ax, 4.5, 4.3, 4.0, 1.15, "日常生活接觸網絡的生成", "把每個人放進住處、學校、職場\n與當天造訪的場所", INK, 12, 9.5)
    box(ax, 9.6, 4.3, 3.3, 1.15, "輸出", "人與場所的二分網絡\n人與人的接觸關係、緊急狀態", MID, 11.5, 9.5)
    arrow(ax, (3.45, 4.87), (4.45, 4.87), lw=1.8)
    arrow(ax, (8.55, 4.87), (9.55, 4.87), lw=1.8)
    stage = [("一　人口與住處", "誰和誰住在一起？", "步驟1–4", "根分身點", BLUE), ("二　角色與照顧", "白天在哪裡上課或受照顧？", "步驟5–6", "班級、寢室與照顧單元", GREEN),
             ("三　場所與職位", "在哪裡工作？", "步驟7–13", "職場的固定分身點", GREEN), ("四　外出與造訪", "今天出門嗎？去哪裡？", "步驟14–16", "隨機分身點", ORANGE), ("五　接觸關係", "誰可能接觸誰？", "投影", "緊密與偶然接觸", PURPLE)]
    ax.plot([6.5, 6.5], [4.3, 3.75], color=SOFT, lw=1.3)
    ax.plot([1.2, 11.8], [3.75, 3.75], color=SOFT, lw=1.3)
    for j, (t, q, s, out, c) in enumerate(stage):
        x = 0.1 + j * 2.65
        arrow(ax, (x + 1.1, 3.75), (x + 1.1, 3.35))
        box(ax, x, 1.75, 2.2, 1.55, t, f"{q}\n{s}", c, 11, 8.6, gap=0.12)
        if j < 4:
            arrow(ax, (x + 2.24, 2.52), (x + 2.61, 2.52), lw=1.8)
        arrow(ax, (x + 1.1, 1.72), (x + 1.1, 1.12), color=c)
        box(ax, x, 0.45, 2.2, 0.62, out, color=c, fs=9.6, fill=False)
    for y, s in ((4.87, "第0層"), (2.52, "第1層"), (0.76, "產出")):
        ax.text(-0.25, y, s, rotation=90, ha="center", va="center", fontsize=10, color=SOFT)
    ax.set_xlim(-0.45, 13)
    ax.set_ylim(0.35, 5.55)
    ax.axis("off")
    save(fig, "overview")
    keep("overview", "作者整理", ("第0層", ("次序", "方框", "內容"), ((1, "輸入", "人口數N、亂數種子；47個參數（官方統計與假設）"), (2, "日常生活接觸網絡的生成", "把每個人放進住處、學校、職場與當天造訪的場所"), (3, "輸出", "人與場所的二分網絡；人與人的接觸關係、緊急狀態"))),
         ("第1層與產出", ("階段", "回答的問題", "步驟", "產出"), [x[:4] for x in stage]))


STEPS = [(1, "年齡與機構", 0, 0, BLUE), (2, "就學與住宿", 0, 1, BLUE), (3, "家庭規模", 0, 2, BLUE), (4, "家庭成員", 0, 3, BLUE), (5, "就業與角色", 1, 0, GREEN), (6, "班級與照顧單元", 1, 1, GREEN),
         (7, "開放場所", 2, 0, GREEN), (8, "自家經營者", 2, 1, GREEN), (9, "業務員", 2, 2, GREEN), (10, "固定去處數", 2, 3, GREEN), (11, "部門", 3, 0, GREEN), (12, "場所移入家庭", 3, 1, GREEN), (13, "職位指派", 3, 2, GREEN),
         (14, "當天是否外出", 4, 0, ORANGE), (15, "造訪場所數", 4, 1, ORANGE), (16, "選擇造訪場所", 4, 2, ORANGE)]
MAKES = {1: "年齡組、機構住民", 2: "學生、學制、住宿、補習", 3: "各戶人數", 4: "住在家庭者的住處", 5: "就業者、幼兒與長者去處", 6: "寢室、單元、教師與照顧人員", 7: "型別、容量、職位數", 8: "保母、店主、工作室主", 9: "業務員、上班族",
         10: "每人的固定分身點數", 11: "各部門職位數", 12: "營業家庭、場所總表", 13: "工作的固定分身點", 14: "外出者", 15: "隨機分身點數", 16: "隨機分身點"}


def fig_flow():
    """圖3：第2層的16個步驟與主要的資料依賴。"""
    fig, ax = plt.subplots(figsize=(13, 8.6))
    W, H, DX, DY = 2.35, 0.92, 2.95, 1.42
    at = {n: (1.35 + c * DX, 7.1 - r * DY) for n, _, r, c, _ in STEPS}
    lane = [("階段一\n人口與住處", 0, 0, BLUE), ("階段二\n角色與照顧", 1, 1, GREEN), ("階段三\n場所與職位", 2, 3, GREEN), ("階段四\n外出與造訪", 4, 4, ORANGE), ("階段五\n接觸關係", 5, 5, PURPLE)]
    for s, a, b, c in lane:
        y0, y1 = 7.1 - b * DY - 0.2, 7.1 - a * DY + H + 0.2
        ax.add_patch(Rectangle((-0.1, y0), 13.2, y1 - y0, fc=PALE[c], ec="none", alpha=0.45, zorder=0))
        ax.text(0.55, (y0 + y1) / 2, s, ha="center", va="center", fontsize=10.3, color=INK, linespacing=1.6)
    for n, t, r, c, col in STEPS:
        x, y = at[n]
        box(ax, x, y, W, H, f"{n}　{t}", MAKES[n], col, 10.3, 8.7, fill=False)
    for a, b in ((1, 2), (2, 3), (3, 4), (5, 6), (7, 8), (8, 9), (9, 10), (11, 12), (12, 13), (14, 15), (15, 16)):
        arrow(ax, (at[a][0] + W + 0.03, at[a][1] + H / 2), (at[b][0] - 0.03, at[b][1] + H / 2))
    for a, b in ((4, 5), (6, 7), (10, 11), (13, 14)):      # 換列
        (x0, y0), (x1, y1) = at[a], at[b]
        m = y0 - (DY - H) / 2
        ax.plot([x0 + W / 2, x0 + W / 2, x1 + W / 2], [y0, m, m], color=SOFT, lw=1.4, zorder=1.5)
        arrow(ax, (x1 + W / 2, m), (x1 + W / 2, y1 + H + 0.02))
    five = [("固定分身點共處", "緊密接觸"), ("任一分身點共處", "全部接觸"), ("只留根分身點", "緊急狀態")]
    y = 7.1 - 5 * DY
    for j, (a, b) in enumerate(five):
        box(ax, 1.35 + j * DX, y, W, H, b, a, PURPLE, 10.3, 8.7, fill=False)
    x0, y0 = at[16]
    m = y0 - (DY - H) / 2
    ax.plot([x0 + W / 2] * 2, [y0, m], color=SOFT, lw=1.4, zorder=1.5)
    ax.plot([1.35 + W / 2, 1.35 + 2 * DX + W / 2], [m, m], color=SOFT, lw=1.4, zorder=1.5)
    for j in range(3):
        arrow(ax, (1.35 + j * DX + W / 2, m), (1.35 + j * DX + W / 2, y + H + 0.02))
    note = [(2, 0, "住宿生先離開家庭，\n再決定戶數"), (6, 1, "送托幼兒的組數\n決定保母人數（步驟8）"), (13, 3, "職位數先滿足需求，\n再逐一指派")]
    for n, r, s in note:
        ax.text({0: 12.25, 1: 8.2, 3: 11.3}[r], 7.1 - r * DY + H / 2, s, fontsize=8.8, color=SOFT, va="center", ha="center" if r == 0 else "left", linespacing=1.5, visible=r != 0)
    ax.text(10.35, 7.1 - 4 * DY + H / 2, "人多的場所更吸引人，\n直到額滿", fontsize=8.8, color=SOFT, va="center", linespacing=1.5)
    ax.set_xlim(-0.1, 13.1)
    ax.set_ylim(-0.25, 8.25)
    ax.axis("off")
    save(fig, "flow")
    part = lambda r: next(s.replace("\n", "　") for s, a, b, _ in lane if a <= r <= b)
    seq = [(a, a + 1) for a in range(1, 16)]
    keep("flow", "作者整理", ("步驟", ("步驟", "名稱", "產出", "所屬階段", "列", "欄"), [(n, t, MAKES[n], part(r), r + 1, c + 1) for n, t, r, c, _ in STEPS]), ("執行次序的箭號", ("起", "迄"), [*seq, *((16, b) for _, b in five)]),
         ("階段五", ("接觸關係", "推導方式"), [(b, a) for a, b in five]), ("圖中的註解", ("位置", "文字"), [(f"步驟{n}旁", s.replace("\n", "")) for n, r, s in note if r] + [("步驟16旁", "人多的場所更吸引人，直到額滿")]))


# ---------------- 階段一 ----------------
def fig_population(networks=24):
    """圖4：各年齡組的就學、就業與機構居住情形。"""
    T = np.zeros((14, 4))
    for s in range(networks):
        w, _ = generate(p, N, s)
        work = np.isin(w.r, (WK, FW, TE, CG, OW))
        for j, m in enumerate((w.r == ST, work, ~work & (w.r != ST) & (w.r != IN), w.r == IN)):
            T[:, j] += np.bincount(w.g[m], minlength=14) / N / networks
    fig, ax = plt.subplots(figsize=(9.6, 4))
    low = np.zeros(14)
    for j, (s, c, h) in enumerate((("學生", GREEN, ""), ("就業者", BLUE, ""), ("未就學也未就業", "#c9c9c9", "///"), ("機構住民", INK, ""))):
        ax.bar(range(14), T[:, j], 0.78, bottom=low, color=c, label=s, hatch=h, edgecolor="white", lw=0.6)
        low += T[:, j]
    x = np.array(p.age_w) / sum(p.age_w)
    ax.scatter(range(14), x, marker="_", s=330, color=INK, lw=1.6, label="官方年齡分布", zorder=4)
    ax.set_xticks(range(14), [s.replace("-", "–") for s in BANDS])
    label(ax, "", "年齡（歲）", "占總人口")
    ax.yaxis.set_major_formatter(PERCENT)
    ax.legend(frameon=False, fontsize=9.3, loc="upper left", ncol=2)
    save(fig, "population")
    keep("population", f"生成結果為{networks}個10,000人的網絡，由sminet以預設參數生成，種子為0至{networks - 1}；官方年齡分布為表23的q^age", ("占總人口的比率", ("年齡組", "官方年齡分布", "學生", "就業者", "未就學也未就業", "機構住民"), [(s, x[i], *T[i]) for i, s in enumerate(BANDS)]))


def fig_household(networks=24):
    """圖5：家庭的形成；(a)至(c)為14人的示例，(d)為生成結果與官方分布。"""
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.7), gridspec_kw=dict(width_ratios=(1, 1, 1, 1.35), wspace=0.16))
    size, cut = [1, 1, 2, 3, 4, 3], 2                     # 最後一戶原抽得5人，截去2席
    kind = [["E"], ["A"], ["A", "E"], ["A", "A", "C"], ["E", "A", "C", "C"], ["A", "A", "C"]]
    col, name = {"E": ORANGE, "A": BLUE, "C": GREEN}, {"E": "長", "A": "成", "C": "少"}
    for k, ax in enumerate(axes[:3]):
        for h, n in enumerate(size):
            y = 5 - h
            for q in range(n + (cut if h == 5 and k == 0 else 0)):
                gone = q >= n
                show = k == 2 or k == 1 and q == 0
                new = k == 2 and q > 0
                c = col[kind[h][q]] if show and not gone else "white"
                ax.add_patch(Rectangle((q + 0.08, y + 0.1), 0.84, 0.8, fc=c, ec="#bdbdbd" if gone or not show else c, lw=1.1, ls="--" if gone else "-", alpha=1 if new or k == 1 or not show else 0.42))
                if gone:
                    ax.plot([q + 0.2, q + 0.8], [y + 0.25, y + 0.75], color="#bdbdbd", lw=1)
                if show and not gone:
                    ax.text(q + 0.5, y + 0.49, name[kind[h][q]], ha="center", va="center", fontsize=9, color="white" if new or k == 1 else INK)
            ax.text(-0.12, y + 0.5, f"戶{h + 1}", ha="right", va="center", fontsize=8.8, color=SOFT)
        ax.set_xlim(-0.8, 5.3)
        ax.set_ylim(-0.15, 6.1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(("(a) 抽取各戶人數", "(b) 先安排獨居者與成年人", "(c) 其餘的人填滿空位")[k], fontsize=11, color=INK, loc="left")
    axes[1].legend(handles=[Rectangle((0, 0), 1, 1, fc=col[k], label=s) for k, s in (("E", "65歲以上"), ("A", "20至64歲"), ("C", "未滿20歲"))], frameon=False, fontsize=8.8, ncol=3, loc="upper center",
                   bbox_to_anchor=(0.5, 0.0), columnspacing=1, handlelength=1, handletextpad=0.4)
    got = np.zeros((networks, 9))
    for s in range(networks):
        w, _ = generate(p, N, s)
        m = resident_count(w)[w.s == HOME]
        got[s] = np.bincount(np.minimum(m, 9), minlength=10)[1:] / len(m)
    ax = axes[3]
    ax.bar(np.arange(1, 10), np.array(p.hh_w) / 100, 0.72, color="#cfcfcf", label="官方分布")
    ax.errorbar(np.arange(1, 10), got.mean(0), got.std(0, ddof=1) * 2, fmt="o", ms=5, color=BLUE, capsize=3, lw=1.3, label=f"生成結果（±2個標準差）")
    label(ax, "(d) 戶量分布", "每戶人數", "占家庭戶數")
    ax.set_xticks(range(1, 10), [*map(str, range(1, 9)), "9+"])
    ax.yaxis.set_major_formatter(PERCENT)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "household")
    who = {"E": "65歲以上", "A": "20至64歲", "C": "未滿20歲"}
    keep("household", f"(a)至(c)為作者設計的14人示例；(d)的官方分布為DGBAS（n.d.-b）第28表，生成結果為{networks}個10,000人的網絡，由sminet以預設參數生成，種子為0至{networks - 1}",
         ("(a)至(c)的席位", ("戶", "席位", "截去", "成員", "安排的步驟"), [(h + 1, q + 1, q >= n, "" if q >= n else who[kind[h][q]], "" if q >= n else "(b)" if q == 0 else "(c)") for h, n in enumerate(size) for q in range(n + (cut if h == 5 else 0))]),
         ("(d) 戶量分布", ("每戶人數", "官方分布", "生成結果的平均", "標準差", "誤差線（2個標準差）"), [("9以上" if j == 8 else j + 1, p.hh_w[j] / 100, got.mean(0)[j], got.std(0, ddof=1)[j], 2 * got.std(0, ddof=1)[j]) for j in range(9)]),
         ("(d) 各網絡的戶量分布", ("種子", *(f"{j}人" for j in range(1, 9)), "9人以上"), [(s, *got[s]) for s in range(networks)]))


# ---------------- 階段二 ----------------
def role_shares(networks=24):
    """各角色占總人口的平均比率。"""
    return np.mean([np.bincount(generate(p, N, s)[0].r, minlength=NR) / N for s in range(networks)], 0)


def fig_roles():
    """圖6：角色的決策樹。"""
    q = role_shares()
    P = lambda *r: f"{100 * sum(q[x] for x in r):.1f}%" if sum(q[x] for x in r) >= 0.02 else f"{100 * sum(q[x] for x in r):.2f}%"
    work = (TE, CG, OW, FW, WK)
    fig, ax = plt.subplots(figsize=(13, 6.6))
    W, H = 2.45, 0.46
    X = (0, 3.3, 6.7, 10.1)

    tree, up = [], {}

    def node(level, y, s, share, c, end=False):
        tree.append((s, level + 1, share))
        ax.add_patch(FancyBboxPatch((X[level], y - H / 2), W, H, boxstyle="round,pad=0,rounding_size=0.06", fc=PALE[c] if end else "white", ec=c, lw=1.5, zorder=2))
        ax.text(X[level] + 0.12, y, s, va="center", fontsize=9.8, color=INK, zorder=3)
        ax.text(X[level] + W - 0.12, y, share, va="center", ha="right", fontsize=9.4, color=SOFT, zorder=3)
        return X[level], y, s

    def link(a, b, s="", m=None):
        up[b[2]] = (a[2], s)
        x0, m = a[0] + W, m or (a[0] + W + b[0]) / 2 - 0.1
        ax.plot([x0, m, m, b[0]], [a[1], a[1], b[1], b[1]], color="#a8a8a8", lw=1.2, zorder=1)
        if s:
            ax.text(b[0] - 0.06, b[1] + 0.1, s, ha="right", va="bottom", fontsize=7.8, color=SOFT)
    top = node(0, 3.4, "全部人口", "100%", INK)
    inst = node(3, 6.6, "機構住民", P(IN), MID, True)
    link(top, inst, "步驟1", (W + X[1]) / 2 - 0.1)
    stu = node(3, 6.0, "學生", P(ST), GREEN, True)
    link(top, stu, "步驟2", (W + X[1]) / 2 - 0.1)
    emp = node(1, 4.2, "就業者", P(*work), BLUE)
    link(top, emp, "步驟5")
    for y, r, s in ((5.4, TE, "步驟6"), (4.8, CG, "步驟6"), (4.2, OW, "步驟8"), (3.6, FW, "步驟9"), (3.0, WK, "步驟9")):
        link(emp, node(3, y, ROLE_ZH[r], P(r), BLUE, True), s)
    idle = node(1, 1.2, "未就業者", P(CH, NU, HM, EL, SE, DC), ORANGE)
    link(top, idle, "步驟5")
    kid, mid, old = node(2, 2.1, "0至5歲", P(CH, NU), ORANGE), node(2, 1.2, "15至64歲", P(HM), ORANGE), node(2, 0.0, "65歲以上", P(EL, SE, DC), ORANGE)
    for b in (kid, mid, old):
        link(idle, b)
    for a, y, r in ((kid, 2.4, CH), (kid, 1.8, NU), (mid, 1.2, HM), (old, 0.6, SE), (old, 0.0, DC), (old, -0.6, EL)):
        link(a, node(3, y, ROLE_ZH[r], P(r), ORANGE, True))
    ax.set_xlim(-0.1, 12.7)
    ax.set_ylim(-0.95, 6.95)
    ax.axis("off")
    save(fig, "roles")
    exact = {ROLE_ZH[r]: q[r] for r in range(NR)} | {"全部人口": 1.0, "就業者": q[list(work)].sum(), "未就業者": q[[CH, NU, HM, EL, SE, DC]].sum(), "0至5歲": q[[CH, NU]].sum(), "15至64歲": q[HM], "65歲以上": q[[EL, SE, DC]].sum()}
    keep("roles", "24個10,000人的網絡，由sminet以預設參數生成，種子為0至23", ("決策樹的節點", ("節點", "層", "上一層的節點", "決定的步驟", "占總人口", "圖中的標示"), [(s, k, *up.get(s, ("", "")), exact[s], v) for s, k, v in tree]))


def fig_units(networks=24):
    """圖7：編組方法的示例，以及各學制班級人數。"""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw=dict(width_ratios=(1.15, 1), wspace=0.14))
    n, m = 11, 3
    for j in range(n):
        x = j * 0.62
        a.scatter(x, 3.3, s=250, color=GREEN, zorder=3)
        a.text(x, 3.29, str(j + 1), color="white", ha="center", va="center", fontsize=9, zorder=4)
        c = j % m
        u = 0.35 + c * 2.35 + (j // m) * 0.46
        arrow(a, (x, 3.06), (u, 1.5), color="#bbbbbb", lw=0.9)
        a.scatter(u, 1.28, s=200, color=GREEN, zorder=3)
        a.text(u, 1.27, str(j + 1), color="white", ha="center", va="center", fontsize=8, zorder=4)
    for c in range(m):
        k = len(range(c, n, m))
        a.add_patch(FancyBboxPatch((c * 2.35, 0.55), 2.05, 1.02, boxstyle="round,pad=0,rounding_size=0.08", fc=PALE[GREEN], ec=GREEN, lw=1.4, zorder=1))
        a.text(c * 2.35 + 1.02, 0.77, f"班級{c + 1}：學生{k}＋教師1", ha="center", va="center", fontsize=8.8, color=INK, zorder=3)
    a.text(-0.2, 3.75, "11名學生，設定每班4人 → ⌈11/4⌉＝3班；隨機排序後輪流編入", fontsize=9.5, color=SOFT)
    a.set_xlim(-0.4, 7)
    a.set_ylim(0.4, 4.05)
    a.axis("off")
    a.set_title("(a) 編組方法", fontsize=11, loc="left", color=INK)
    size = [[] for _ in range(5)]
    for s in range(networks):
        g, inst = g_ages(p, N, s)
        level = g_students(p, g, inst, s)[1]
        for L in range(5):
            k = int((level == L).sum())
            c = int(np.ceil(k / p.class_size[L] - 1e-9))
            size[L] += [k // c + (j < k % c) for j in range(c)]
    for L in range(5):
        v = np.array(size[L])
        b.scatter(np.random.default_rng(L).uniform(-0.2, 0.2, len(v)) + L, v, s=9, color=GREEN, alpha=0.35, lw=0)
        b.plot([L - 0.33, L + 0.33], [p.class_size[L]] * 2, color=INK, lw=2, label="設定的平均人數" if L == 0 else None)
        b.plot([L - 0.33, L + 0.33], [v.mean()] * 2, color=ORANGE, lw=2, ls="--", label="生成結果的平均" if L == 0 else None)
    b.set_xticks(range(5), ["幼兒園", "國小", "國中", "高中職", "大專"])
    label(b, "(b) 班級人數（不含教師）", "", "人")
    b.set_ylim(0, 44)
    b.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "units")
    level = ["幼兒園", "國小", "國中", "高中職", "大專"]
    keep("units", f"(a)為作者設計的示例；(b)為{networks}個10,000人的網絡，由sminet以預設參數生成，種子為0至{networks - 1}。圖中各點的橫向位置是為了避免重疊而隨機錯開，沒有意義", ("(a) 輪流編入", ("排序後的學生", "班級", "班內順位"), [(j + 1, j % m + 1, j // m + 1) for j in range(n)]),
         ("(b) 平均人數", ("學制", "設定的平均人數", "生成結果的平均", "班級數"), [(s, p.class_size[L], np.mean(size[L]), len(size[L])) for L, s in enumerate(level)]), ("(b) 各點", ("學制", "班級人數", "班級數"), [(s, v, k) for L, s in enumerate(level) for v, k, _ in survival(size[L])]))


# ---------------- 階段三 ----------------
def fig_venues(networks=24):
    """圖8：開放場所的容量、型別與職位數。"""
    C, K = [], []
    for s in range(networks):
        w, _ = generate(p, N, s)
        k = public_type(w)
        m = k >= OPEN[0]
        C.append(public_capacity(w)[m])
        K.append(k[m])
    C, K = np.concatenate(C), np.concatenate(K)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.4, 3.8), gridspec_kw=dict(wspace=0.32, width_ratios=(1, 1.25, 1)))
    x = np.arange(p.c_min, p.c_max + 1)
    a.plot(x, pl_pmf(p.beta, p.c_min, p.c_max)[::-1].cumsum()[::-1], color=ORANGE, lw=2, label="設定的分布")
    s = np.sort(C)
    a.plot(s, 1 - np.arange(len(s)) / len(s), ".", ms=3.5, color=BLUE, label="生成的場所")
    a.set_xscale("log")
    a.set_yscale("log")
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.legend(frameon=False, fontsize=9, loc="lower left")
    label(a, "(a) 一日容量", "容量（人）", "容量不小於橫軸的比率", "both")
    a.yaxis.set_major_formatter(PERCENT)
    edge = [10, 20, 40, 100, 200, 1001]
    group = (("餐廳與商店", (10, 11), ORANGE), ("診所", (12,), "#f8b995"), ("餐酒館、社團與巴士", (13, 14, 15), BLUE), ("博物館、運動場館、溜冰館、電影院", (16, 17, 18, 19), GREEN), ("百貨商場", (20,), PURPLE))
    low, mix = np.zeros(5), []
    for t, codes, col in group:
        v = np.array([np.isin(K[(C >= lo) & (C < hi)], codes).mean() for lo, hi in zip(edge, edge[1:])])
        b.bar(range(5), v, 0.74, bottom=low, color=col, edgecolor="white", lw=0.8, label=t)
        low += v
        mix.append((t, *v))
    b.set_xticks(range(5), ["10–19", "20–39", "40–99", "100–199", "200–1000"])
    label(b, "(b) 各容量級距的型別組成", "容量（人）", "占該級距場所")
    b.yaxis.set_major_formatter(PERCENT)
    b.legend(frameon=False, fontsize=8.4, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1)
    q = np.minimum(np.minimum(x, p.q_cap), np.ceil(p.staff_rate * x - 1e-9))
    c.step(x, q, where="post", color=BLUE, lw=2)
    c.axhline(p.home_staff, color=PURPLE, lw=1.4, ls="--")
    c.text(980, p.home_staff + 0.5, "4個以下的小店可設在住家", fontsize=8.8, color=PURPLE, ha="right")
    c.axhline(p.q_cap, color=SOFT, lw=1, ls=":")
    c.text(980, p.q_cap - 1.4, "上限29", fontsize=8.8, color=SOFT, ha="right")
    label(c, "(c) 職位數", "容量（人）", "職位數")
    save(fig, "venues")
    count = {v: (k, y) for v, k, y in survival(C)}
    want, run = pl_pmf(p.beta, p.c_min, p.c_max)[::-1].cumsum()[::-1], [(np.asarray(C) >= v).mean() for v in x]
    keep("venues", f"設定為式（4）與式（5）；生成的場所來自{networks}個10,000人的網絡，由sminet以預設參數生成，種子為0至{networks - 1}", ("(a) 一日容量", ("容量", "設定：不小於該容量的比率", "生成的場所數", "生成：不小於該容量的比率"), [(v, y, count.get(v, (0,))[0], r) for v, y, r in zip(x, want, run)]),
         ("(b) 各容量級距的型別組成", ("型別", "10–19", "20–39", "40–99", "100–199", "200–1000"), mix), ("(b) 各級距的場所數", ("級距", "場所數"), [(s, ((C >= lo) & (C < hi)).sum()) for s, lo, hi in zip(("10–19", "20–39", "40–99", "100–199", "200–1000"), edge, edge[1:])]),
         ("(c) 職位數", ("容量", "職位數"), list(zip(x, q))), ("(c) 參考線", ("項目", "職位數"), (("可設在住家的上限", p.home_staff), ("單一職場的上限", p.q_cap))))


def fig_business():
    """圖10：商店移入經營者家中前後的容量與名額。"""
    fig, ax = plt.subplots(figsize=(12.6, 3.9))

    def people(x, y, who):
        for j, (s, c) in enumerate(who):
            ax.text(x + j * 0.62, y, s, ha="center", va="center", fontsize=8.8, color="white", bbox=dict(boxstyle="round,pad=0.32,rounding_size=0.7", fc=c, ec="none"), zorder=4)
    box(ax, 0, 2.15, 3.6, 1.45, "", "", BLUE)
    ax.text(0.15, 3.38, "家庭：4人同住", fontsize=10, color=INK, zorder=3)
    people(0.5, 2.85, [("店主", PURPLE), ("家人", BLUE), ("家人", BLUE), ("家人", BLUE)])
    ax.text(0.15, 2.36, "容量4，名額4", fontsize=9.3, color=SOFT, zorder=3)
    box(ax, 0, 0.2, 3.6, 1.45, "", "", ORANGE)
    ax.text(0.15, 1.43, "獨立的商店", fontsize=10, color=INK, zorder=3)
    ax.text(0.15, 0.92, "容量40，職位2", fontsize=9.3, color=SOFT, zorder=3)
    ax.text(0.15, 0.5, "（職位不超過4，可以設在住家）", fontsize=8.8, color=SOFT, zorder=3)
    arrow(ax, (3.75, 1.9), (5.0, 1.9), lw=2.2)
    ax.text(4.36, 2.15, "移入", fontsize=10, ha="center", color=INK)
    box(ax, 5.2, 0.2, 7.2, 3.4, "", "", PURPLE)
    ax.text(5.4, 3.33, "營業家庭：合為一處", fontsize=10.5, color=INK, zorder=3)
    people(5.75, 2.72, [("店主", PURPLE), ("家人", BLUE), ("家人", BLUE), ("家人", BLUE)])
    ax.text(8.55, 2.72, "根分身點：同住者", fontsize=9.2, color=BLUE, va="center", zorder=3)
    people(5.75, 2.12, [("員工", GREEN)])
    ax.text(6.35, 2.12, "固定分身點：員工", fontsize=9.2, color=GREEN, va="center", zorder=3)
    people(8.75, 2.12, [("顧客", ORANGE), ("顧客", ORANGE), ("顧客", ORANGE)])
    ax.text(10.5, 2.12, "隨機分身點：顧客", fontsize=9.2, color=ORANGE, va="center", zorder=3)
    ax.text(5.4, 1.45, "容量　4＋40－1＝43", fontsize=10, color=INK, zorder=3)
    ax.text(5.4, 1.0, "名額　4＋2－1＝5", fontsize=10, color=INK, zorder=3)
    ax.text(5.4, 0.5, "減1：店主同時是同住者與工作者", fontsize=9, color=SOFT, zorder=3)
    ax.text(8.75, 1.45, "吸引力只計店主、員工與顧客", fontsize=9.6, color=INK, zorder=3)
    ax.text(8.75, 1.0, "不計其他3名家人", fontsize=9.6, color=INK, zorder=3)
    ax.set_xlim(-0.05, 12.5)
    ax.set_ylim(0.1, 3.7)
    ax.axis("off")
    save(fig, "business")
    keep("business", "作者設計的示例，依式（9）計算", ("移入前後", ("項目", "家庭（移入前）", "獨立的商店（移入前）", "營業家庭（移入後）"), (("同住者", 4, 0, 4), ("容量", 4, 40, 4 + 40 - 1), ("名額（職位數）", 4, 2, 4 + 2 - 1), ("圖中的店主", 1, 0, 1), ("圖中的其他家人", 3, 0, 3), ("圖中的員工", 0, 0, 1), ("圖中的顧客", 0, 0, 3))))


def fig_jobs(seed=1):
    """圖9：由就業者規模換算為部門規模，以及職位的供需。"""
    from sminet.core.generator import g_departments, g_fixed_count, g_venues
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 3.7), gridspec_kw=dict(wspace=0.2))
    t = team_pmf(p)
    band = lambda v: [v[lo - 1:hi].sum() for lo, hi in p.team_rng]
    man = np.array(p.team_w) / sum(p.team_w)
    w, _ = generate(p, N, seed)
    cram = g_students(p, *g_ages(p, N, seed), seed)[3]
    f = g_fixed_count(p, w.r, cram, seed)
    vQ = g_venues(p, N, seed)[2]
    shop, studio = int((w.t >= OPEN[0]).sum()), int((w.t == DEPT).sum())
    team = g_departments(p, w.r, f, vQ, shop, studio, seed)
    got = np.array([team[(team >= lo) & (team <= hi)].sum() for lo, hi in p.team_rng]) / team.sum()
    for j, (v, s, c, h) in enumerate(((man, "官方：占就業者", "#cfcfcf", ""), (got, "生成：占部門職位", BLUE, ""), (band(t), "換算：占部門數", ORANGE, "///"))):
        z = np.arange(3) + (j - 1) * 0.26
        a.bar(z, v, 0.24, color=c, label=s, hatch=h, edgecolor="white", lw=0.6)
        for x, y in zip(z, v):
            a.text(x, y + 0.012, f"{100 * y:.1f}", ha="center", fontsize=8.4, color=SOFT)
    a.set_xticks(range(3), ["1人", "2至9人", "10至29人"])
    label(a, "(a) 職場規模", "部門職位數", "")
    a.yaxis.set_major_formatter(PERCENT)
    a.legend(frameon=False, fontsize=9, loc="upper center")
    need = (("上班族", int((f[w.r == WK] - 1).sum()), BLUE), ("業務員", int((w.r == FW).sum()), ORANGE), ("教師兼職", int(((w.r == TE) & (f == 3)).sum()), GREEN), ("自家經營者", shop + studio, PURPLE))
    left = 0
    for s, n, c in need:
        b.barh(0, n, 0.42, left=left, color=c, edgecolor="white", label=f"{s} {n:,}")
        left += n
    b.barh(0, team.sum() + vQ.sum() - left, 0.42, left=left, color="white", edgecolor=INK, hatch="////", lw=0.8, label=f"預留 {team.sum() + vQ.sum() - left}")
    b.barh(1, team.sum(), 0.42, color="#8fb8ec", edgecolor="white", label=f"部門職位 {team.sum():,}")
    b.barh(1, vQ.sum(), 0.42, left=team.sum(), color="#f6b48f", edgecolor="white", label=f"開放場所職位 {vQ.sum():,}")
    b.set_yticks([0, 1], ["需求", "供給"])
    b.set_ylim(-1.75, 1.45)
    b.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    label(b, "(b) 職位的供需（一個10,000人的網絡）", "職位數", "", "x")
    b.legend(frameon=False, fontsize=8.8, ncol=3, loc="lower center", columnspacing=1.2)
    save(fig, "jobs")
    size = ("1人", "2至9人", "10至29人")
    keep("jobs", f"官方為DGBAS（2026）表21；生成結果為1個10,000人的網絡，由sminet以預設參數生成，種子為{seed}", ("(a) 職場規模", ("部門職位數", "官方：占就業者", "生成：占部門職位", "換算：占部門數"), list(zip(size, man, got, band(t)))),
         ("(b) 職位的供需", ("類別", "項目", "職位數"), [*(("需求", s, v) for s, v, _ in need), ("需求", "預留", team.sum() + vQ.sum() - left), ("供給", "部門職位", team.sum()), ("供給", "開放場所職位", vQ.sum())]))
    print("圖9：", {s: n for s, n, _ in need}, "部門", len(team), team.sum(), "開放", vQ.sum())


# ---------------- 階段四 ----------------
def fig_outing(networks=24):
    """圖11：外出率、時間限制與造訪場所數。"""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.6, 4), gridspec_kw=dict(wspace=0.36, width_ratios=(0.95, 1.05, 1.05)))
    rows = [("學生，未滿15歲", 1.0), ("教師與照顧人員", 1.0), ("送托幼兒、日照長者", 1.0), ("上班族與業務員", p.out_p[WK]), ("學生，15歲以上", p.out_p[ST]), ("長者", p.out_p[EL]), ("居家幼兒", p.out_p[CH]), ("居家成人", p.out_p[HM]), ("自家經營者", p.out_p[OW]), ("機構住民", 0.0)]
    known = (3, 4, 5, 7)
    for j, (s, v) in enumerate(rows[::-1]):
        i = len(rows) - 1 - j
        a.barh(j, v, 0.66, color=BLUE if i in known else "#c9c9c9", hatch="" if i in known else "///", edgecolor="white")
        a.text(v + 0.02, j, f"{100 * v:.1f}%", va="center", fontsize=8.6, color=SOFT)
    a.set_yticks(range(len(rows)), [s for s, _ in rows[::-1]])
    a.set_xlim(0, 1.2)
    a.xaxis.set_major_formatter(PERCENT)
    a.legend(handles=[Rectangle((0, 0), 1, 1, fc=BLUE, label="由調查換算"), Rectangle((0, 0), 1, 1, fc="#c9c9c9", hatch="///", ec="white", label="假設")], frameon=False, fontsize=8.8, loc="lower right")
    label(a, "(a) 當天外出率", "", "", "x")
    wt = p.w_time[WK]
    k = np.arange(0, 21)
    tot = wt[0] + wt[1] + k
    y = [24 * wt[0] / tot, 24 * wt[1] / tot, 24 * k / tot]
    y_time = y
    b.stackplot(k, y, colors=[BLUE, GREEN, ORANGE], alpha=0.9)
    lim = kmax(p, WK, 2)
    b.axvline(lim, color=INK, lw=1.6)
    b.axvspan(lim, 20, color="white", alpha=0.6)
    b.text(lim + 0.3, 21.5, f"上限{lim}次", fontsize=9.3, color=INK)
    for s, x, h in (("住處", 1.2, 6), ("職場", 1.2, 17.3), ("隨機造訪", 9.4, 20.6)):
        b.text(x, h, s, color="white", fontsize=9.8)
    b.set_xlim(0, 20)
    b.set_ylim(0, 24)
    b.set_yticks(range(0, 25, 6))
    label(b, "(b) 有1個職位的上班族：一天的時間分配", "隨機造訪次數", "小時", None)
    Z = {WK: [], FW: []}
    for s in range(networks):
        w, _ = generate(p, N, s)
        z, f = visit_target(w), fixed_count(w)
        for r in Z:
            Z[r].append(z[(w.r == r) & (f == 2)])
    dots = []
    for r, col, m, s in ((WK, BLUE, "o", "上班族，1個職位"), (FW, ORANGE, "s", "業務員")):
        x = np.arange(1, 2 + kmax(p, r, 2))
        c.plot(x, pl_pmf(p.alpha[r], 1, x[-1]), color=col, lw=1.8)
        v = np.concatenate(Z[r])
        c.plot(x, [(v == q).mean() for q in x], m, ms=4.5, color=col, mec="white", mew=0.6, label=s)
        dots += [(s, q, y, (v == q).sum(), (v == q).mean()) for q, y in zip(x, pl_pmf(p.alpha[r], 1, x[-1]))]
    c.set_xscale("log")
    c.set_yscale("log")
    c.xaxis.set_major_formatter(ScalarFormatter())
    c.xaxis.set_minor_formatter(NullFormatter())
    c.set_xticks([1, 2, 5, 10, 20, 35])
    label(c, "(c) 外出者造訪的場所數", "住處以外的場所數", "比率", "both")
    c.yaxis.set_major_formatter(PERCENT)
    c.legend(frameon=False, fontsize=9, title="點為生成結果，線為設定", title_fontsize=8.6)
    save(fig, "outing")
    keep("outing", f"(a)為表23的外出率，由MOTC（2021, 2023）換算或為假設；(b)依表24的時間權重計算；(c)的生成結果為{networks}個10,000人的網絡，由sminet以預設參數生成，種子為0至{networks - 1}", ("(a) 當天外出率", ("角色", "外出率", "依據"), [(s, v, "由調查換算" if i in known else "假設") for i, (s, v) in enumerate(rows)]),
         ("(b) 一天的時間分配（小時）", ("隨機造訪次數", "住處", "職場", "隨機造訪"), list(zip(k, *y_time))), ("(b) 上限", ("隨機造訪次數的上限",), [(lim,)]), ("(c) 外出者造訪的場所數", ("角色", "住處以外的場所數", "設定的比率", "生成的人數", "生成的比率"), dots))


def fig_attachment(seed=1):
    """圖12：造訪逐一指派時，場所人數的成長與選擇機率。"""
    w, _ = backbone(p, N, seed)
    start, cap = public_count(w), public_capacity(w)
    from sminet.core.generator import g_attach
    trace = []
    new, _ = g_attach(p, w, seed, trace)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 4), gridspec_kw=dict(wspace=0.24))
    e = np.array([x[1] for x in new])
    t = np.arange(1, len(e) + 1)
    op = np.flatnonzero(public_type(w) >= OPEN[0])
    final = start[op] + np.bincount(e, minlength=w.M)[op]
    order = op[np.argsort(-cap[op])]
    pick = [order[int(q * (len(order) - 1))] for q in (0, 0.012, 0.04, 0.1, 0.25, 0.5)]
    for x, c in zip(pick, plt.cm.Blues(np.linspace(0.95, 0.42, 6))):
        a.plot(t, start[x] + (e == x).cumsum(), color=c, lw=1.9)
        a.plot([t[-1] * 1.005], [cap[x]], marker="_", ms=13, mew=1.8, color=ORANGE)
        a.text(t[-1] * 1.03, cap[x], f"{cap[x]:,}", fontsize=8.6, color=SOFT, va="center")
    a.set_yscale("log")
    a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    a.set_xlim(0, t[-1] * 1.12)
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    label(a, "(a) 6個場所的人數成長", "已指派的造訪次數", "場所人數")
    a.legend(handles=[Line2D([], [], color=BLUE, lw=2, label="當時人數"), Line2D([], [], color=ORANGE, marker="_", ms=12, mew=2, lw=0, label="容量")], frameon=False, fontsize=9, loc="lower right")
    x, y, hits = attachment_kernel(trace, p)              # y在設定成立時的期望值為(人數＋δ)^γ
    b.errorbar(x, y, 2 * y / np.sqrt(hits), fmt="o", color=BLUE, ms=5, capsize=2.5, lw=1.2, label="由模擬估計（±2個標準誤）")
    g = np.geomspace(max(0.8, min(x)), max(x), 50)
    b.plot(g, (g + p.delta) ** p.gamma, color=ORANGE, lw=1.8, label="設定：人數＋1")
    b.set_xscale("log")
    b.set_yscale("log")
    for axis in (b.xaxis, b.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    label(b, "(b) 場所人數與被選中的相對機率", "選擇當時的人數", "相對機率", "both")
    b.legend(frameon=False, fontsize=9)
    save(fig, "attachment")
    names = [f"容量{cap[x]:,}的場所" for x in pick]
    keep("attachment", f"1個10,000人的網絡，由sminet以預設參數生成，種子為{seed}；(b)依sminet/charts/figures.py的attachment_kernel估計", ("(a) 當時人數", ("已指派的造訪次數", *names), list(zip(t, *(start[x] + (e == x).cumsum() for x in pick)))),
         ("(a) 6個場所", ("場所", "容量", "造訪前的人數", "造訪後的人數"), [(s, cap[x], start[x], start[x] + (e == x).sum()) for s, x in zip(names, pick)]),
         ("(b) 由模擬估計", ("選擇當時的人數", "相對機率", "被選中的次數", "誤差線（2個標準誤）"), list(zip(*attachment_kernel(trace, p), 2 * y / np.sqrt(hits)))), ("(b) 設定", ("人數", "人數＋1"), list(zip(g, (g + p.delta) ** p.gamma))))
    print("圖12：造訪", len(e), "額滿比率", round(float((final == cap[op]).mean()), 3), "容量", [int(cap[x]) for x in pick])


def fig_network():
    """圖13：一個小型網絡（與科普短文共用）。"""
    nodes, edges = art.fig_network()
    keep("network", "1個240人的網絡，由sminet以預設參數生成，種子為3；只含最大的連通群體，座標由networkx的spring_layout產生（種子4）", ("節點", ("類別", "編號", "場所類別或角色", "橫座標", "縱座標", "場所當天的人數"), nodes), ("連線", ("人", "場所", "標籤", "分身點"), edges))


# ---------------- 階段五 ----------------
def fig_projection():
    """圖14：圖13的網絡分別投影為接觸關係與場所關係；節點的位置與圖13相同。"""
    from scipy import sparse
    w, at = art.small_network()
    P, E = ({k[1]: v for k, v in at.items() if k[0] == s} for s in "PE")
    W = relations.contacts(w)
    parts = [m.tocoo() for m in relations.split_contacts(W, relations.acquaintance(w))]
    people = [(int(i), int(j), int(v), s) for m, s in zip(parts, ("緊密接觸", "偶然接觸")) for i, j, v in zip(m.row, m.col, m.data) if i in P]
    link = lambda keep_: sparse.csr_matrix((np.ones(keep_.sum(), int), (w.mi[keep_], w.me[keep_])), shape=(w.N, w.M))
    X, F = link(w.ml >= 0), link(w.ml < 3)                 # 全部分身點，以及只取固定分身點
    Y, Z = sparse.triu(X.T @ X, 1).tocoo(), (F.T @ F).tocsr()
    places = [(int(i), int(j), int(v), "固定往來" if Z[i, j] else "隨機往來") for i, j, v in zip(Y.row, Y.col, Y.data) if i in E]
    d, n = relations.contact_degree(W), place_count(w)
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.9), gridspec_kw=dict(wspace=0.02))
    for ax, xy, rows, style in ((a, P, people, (("偶然接觸", ORANGE, 0.24, 0.5), ("緊密接觸", BLUE, 0.5, 0.7))), (b, E, places, (("隨機往來", ORANGE, 0.5, 0.6), ("固定往來", GREEN, 0.75, 0.8)))):
        for z, (s, c, alpha, lw) in enumerate(style, 1):
            q = [r for r in rows if r[3] == s]
            wide = [lw if ax is a else lw + 0.35 * min(r[2] - 1, 8) for r in q]
            ax.add_collection(LineCollection([(xy[r[0]], xy[r[1]]) for r in q], colors=c, alpha=alpha, linewidths=wide, zorder=z))
    q = np.array(list(P.values()))
    a.scatter(q[:, 0], q[:, 1], s=6 + 0.45 * d[list(P)], color=INK, edgecolor="white", lw=0.4, zorder=3)
    kind = {}
    for s, c, m in art.place_kinds(w):
        x = [e for e in np.flatnonzero(m) if e in E]
        kind |= {int(e): s for e in x}
        q = np.array([E[e] for e in x])
        b.scatter(q[:, 0], q[:, 1], s=14 + 4 * n[x], marker="s", color=c, edgecolor="white", lw=0.7, zorder=3, label=s)
    line = lambda c, s: Line2D([], [], color=c, lw=2.2, label=s)
    dot = lambda c, m, s: Line2D([], [], color=c, marker=m, lw=0, ms=6, label=s)
    for ax, s, h in ((a, "(a) 接觸關係", [dot(INK, "o", "人"), line(BLUE, "緊密接觸"), line(ORANGE, "偶然接觸")]),
                     (b, "(b) 場所關係", [*(dot(c, "s", s) for s, c, _ in art.place_kinds(w)), line(GREEN, "固定往來"), line(ORANGE, "隨機往來")])):
        ax.autoscale_view()
        ax.axis("off")
        ax.set_title(s, fontsize=12, loc="left", color=INK)
        ax.legend(handles=h, frameon=False, fontsize=9.6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.02), columnspacing=1.6, handletextpad=0.5)
    save(fig, "projection")
    keep("projection", "與圖13相同的240人網絡（種子3）與座標，只含最大的連通群體；關係由分身點投影而得", ("(a) 人", ("編號", "角色", "橫座標", "縱座標", "接觸人數"), [(i, ROLE_ZH[w.r[i]], *v, d[i]) for i, v in P.items()]), ("(a) 接觸關係", ("人", "另一人", "共同到過的場所數", "關係"), people),
         ("(b) 場所", ("編號", "類別", "橫座標", "縱座標", "當天的人數"), [(e, kind[e], *v, n[e]) for e, v in E.items()]), ("(b) 場所關係", ("場所", "另一場所", "共同的人數", "關係"), places))
    count = lambda rows: {s: sum(r[3] == s for r in rows) for s in dict.fromkeys(r[3] for r in rows)}
    print("圖14：人", len(P), "場所", len(E), "分身點", sum(i in P for i in w.mi), "接觸", len(people), count(people), "場所", len(places), count(places), "開放場所的場所關係", sum("開放場所" in (kind[r[0]], kind[r[1]]) for r in places), "平均", d[list(P)].mean(), "共同場所數", np.bincount([r[2] for r in people]))


def fig_contacts(networks=100):
    """圖15：三種接觸人數的分布，以及各角色的接觸人數。"""
    with Pool() as pool:
        _, deg, _, roles = zip(*pool.map(art.measure, range(networks), chunksize=2))
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw=dict(wspace=0.34))
    curve = []
    for q, s, c, ls in ((0, "全部接觸", ORANGE, "-"), (1, "緊密接觸", BLUE, "--"), (2, "緊急狀態", INK, ":")):
        x = np.sort(np.concatenate([z[q] for z in deg]))
        n = len(x)
        y = (n - np.arange(n)) / n
        a.plot(x[x > 0], y[x > 0], color=c, lw=2.3, ls=ls, label=s)
        curve.append((f"(a) {s}", ("接觸人數", "人數", "不小於該接觸人數的比率"), survival(x)))
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_ylim(1e-6, 1.6)
    a.xaxis.set_major_formatter(ScalarFormatter())
    label(a, "(a) 接觸人數的分布", "接觸人數", "接觸人數不小於橫軸的比率", "both")
    a.yaxis.set_major_formatter(PERCENT)
    a.legend(frameon=False, fontsize=9.3, loc="lower left")
    role = [[np.concatenate([z[q][r == k] for z, r in zip(deg, roles)]) for q in (0, 1)] for k in range(NR)]
    order = sorted(range(NR), key=lambda k: np.median(role[k][0]))
    for j, k in enumerate(order):
        lo, mid, hi = np.percentile(role[k][0], (25, 50, 75))
        b.plot([lo, hi], [j, j], color="#f9c6a8", lw=6, solid_capstyle="round", zorder=2)
        b.scatter(mid, j, s=42, color=ORANGE, edgecolor="white", lw=1.1, zorder=3)
        b.scatter(np.median(role[k][1]), j, s=34, color=BLUE, marker="D", edgecolor="white", lw=1, zorder=4)
    b.set_xscale("symlog", linthresh=1)
    b.set_xlim(-0.1, 300)
    b.set_xticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    b.set_yticks(range(NR), [ROLE_ZH[k] for k in order])
    label(b, "(b) 各角色的接觸人數", "接觸人數", "", "x")
    b.legend(handles=[Line2D([], [], color="#f9c6a8", lw=6, label="全部接觸，中間50%"), Line2D([], [], color=ORANGE, marker="o", lw=0, label="全部接觸，中位數"), Line2D([], [], color=BLUE, marker="D", lw=0, label="緊密接觸，中位數")],
             frameon=False, fontsize=8.8, loc="lower right", bbox_to_anchor=(1.02, 0.0))
    save(fig, "contacts")
    keep("contacts", f"{networks}個10,000人的網絡，由sminet以預設參數生成，種子為0至{networks - 1}；接觸人數為0者不畫在對數軸上", *curve, ("(b) 各角色的接觸人數", ("角色", "全部接觸，第25百分位", "全部接觸，中位數", "全部接觸，第75百分位", "緊密接觸，中位數", "人數"),
         [(ROLE_ZH[k], *np.percentile(role[k][0], (25, 50, 75)), np.median(role[k][1]), len(role[k][0])) for k in order[::-1]]))
    print("圖15：各角色中位數", {ROLE_ZH[k]: (float(np.median(role[k][0])), float(np.median(role[k][1]))) for k in order[::-1]})


def fig_mixing():
    """圖16：年齡別接觸矩陣。"""
    M = results("穩固性結果")["年齡別接觸"]
    cmap = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#8fbaf0", BLUE, "#123f73"])
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), gridspec_kw=dict(wspace=0.28))
    for ax, k, s, lim in zip(axes, ("緊密", "全部"), ("(a) 緊密接觸", "(b) 全部接觸"), ((0.05, 35), (1, 35))):
        im = ax.imshow(np.array(M[k]), cmap=cmap, norm=LogNorm(*lim), origin="lower", aspect="equal")
        ax.set_xticks(range(14), [x.replace("-", "–") for x in BANDS], rotation=60, ha="right", rotation_mode="anchor", fontsize=8.2)
        ax.set_yticks(range(14), [x.replace("-", "–") for x in BANDS], fontsize=8.2)
        ax.set_title(s, fontsize=11, loc="left", color=INK)
        ax.set_xlabel("接觸者的年齡", fontsize=9.3, color=SOFT)
        ax.set_ylabel("本人的年齡", fontsize=9.3, color=SOFT)
        ax.tick_params(length=0, colors=SOFT)
        for z in ax.spines.values():
            z.set_visible(False)
        bar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, format=FuncFormatter(lambda v, _: f"{v:g}"))
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=8.4, colors=SOFT)
        bar.set_label("平均接觸人數", fontsize=8.8, color=SOFT)
    save(fig, "mixing")
    keep("mixing", "verification/穩固性結果.json，由verification/robustness.py產生", *((f"({s}) {k}接觸：列為本人，欄為接觸者", ("本人的年齡", *BANDS), [(x, *v) for x, v in zip(BANDS, M[k])]) for s, k in (("a", "緊密"), ("b", "全部"))))


# ---------------- 網絡的結構 ----------------
EDGES = np.unique(np.round(np.geomspace(1, 4000, 25)).astype(int))      # 圖17b依關係數分組的區間端點；各網絡共用，才能合併
KIND = {"P": "接觸關係", "E": "場所關係"}
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def structure(seed):
    """第3.6節所用的一個網絡的結構量。種子、人口與抽樣方式都與verification/robustness.py的基準網絡相同，因此共有的指標必須與表18一致。"""
    w, _ = generate(p, N, seed)
    W, K = relations.contacts(w), relations.acquaintance(w)
    d = relations.contact_degree(W)
    s = SimpleNamespace(world=w, contacts=W, known=K, degree=d, count=place_count(w))      # 圖表層的函式只讀取這幾項
    Y, F = place_links(w)
    side = {"P": (W, d, relations.split_contacts(W, K)[0], (w.mi, w.me)), "E": (Y, relations.contact_degree(Y), F, (w.me, w.mi))}
    core, out = cores(s), {}
    for (k, (A, x, blue, links)), label in zip(side.items(), components(w)):
        big, T = giant(label), A.tocoo()
        far = sample_distances(*links, big, len(x), seed)
        near = (np.bincount(T.row, weights=x[T.col], minlength=len(x)) + np.bincount(T.col, weights=x[T.row], minlength=len(x)))[x > 0] / x[x > 0]
        b = np.searchsorted(EDGES, x[x > 0], side="right") - 1
        count = lambda v=None: np.bincount(b, weights=v, minlength=len(EDGES))
        out[k] = {"節點數": len(x), "關係數": A.nnz, "藍": blue.nnz / A.nnz, "平均": x.mean(), "變異係數": x.std() / x.mean(), "異質性": (x.astype(float) ** 2).mean() / x.mean(),
                  "最大連通群體": len(big) / len(x), "群聚係數": sample_clustering(A, seed)[1].mean(), "平均路徑長度": far.mean(), "同配": assortativity(A, x), "最大核數": int(core[k].max()),
                  "距離": np.bincount(far, minlength=16)[:16], "核數": np.bincount(core[k]), "鄰居": (count(), count(x[x > 0]), count(near))}
    kind = np.array(CATEGORY)[w.s]
    out["類別"] = [np.bincount(side["E"][1][kind == c]) for c in range(len(CATEGORY_ZH))]
    out["最大場所"] = int(s.count.max())
    out["場合"] = settings(s)[["接觸對數", "緊密接觸", "偶然接觸", "只來自這一類的對數"]].to_numpy() / W.nnz
    curves, cases = removal(s)
    out["移除"], out["關閉"] = curves["最大分量占人口的比例"].to_numpy(), cases[["關閉的場所數", "最大分量占人口的比例", "平均接觸度"]].to_numpy()
    return out


@lru_cache(maxsize=1)
def structures(networks=400):
    """networks個基準網絡的結構量；圖17、表12與表13共用，因此只算一次。"""
    with Pool() as pool:
        return pool.map(structure, range(networks), chunksize=2)


def pooled(rows):
    """把各網絡長度不同的次數分布補齊後相加。"""
    n = max(map(len, rows))
    return sum(np.pad(r, (0, n - len(r))) for r in rows)


def tail(count):
    """由次數分布（索引為數值）得到(數值, 不小於該數值的比率)，只列出現過的正值；分母含數值為0者。"""
    v = np.flatnonzero(count)
    v = v[v > 0]
    return v, (count[::-1].cumsum()[::-1] / count.sum())[v]


def fig_structure():
    """圖17：建成網絡的結構，取400個基準網絡。"""
    S = structures()
    fig, ((a, b, c), (d, e, f)) = plt.subplots(2, 3, figsize=(13.2, 8.0), gridspec_kw=dict(wspace=0.36, hspace=0.46))
    shown, both = [], (("P", INK, "o"), ("E", MID, "s"))
    share = np.mean([x["場合"] for x in S], axis=0)      # (a) 接觸發生在哪一類場所
    x = np.arange(len(CATEGORY_ZH))
    a.bar(x, share[:, 1], width=0.56, color=BLUE, label="緊密接觸", zorder=2)
    a.bar(x, share[:, 2], width=0.56, bottom=share[:, 1], color=ORANGE, label="偶然接觸", zorder=2)
    for q, v in zip(x, share[:, 0]):
        a.annotate(f"{100 * v:.1f}%", (q, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.6, color=SOFT)
    a.set_xticks(x, CATEGORY_ZH)
    a.set_ylim(0, 1.02)
    a.yaxis.set_major_formatter(PERCENT)
    label(a, "(a) 接觸發生在哪一類場所", "兩人共同到過的場所", "占全部接觸關係的比率")
    a.legend(frameon=False, fontsize=9.0, loc="upper left")
    shown.append(("(a) 接觸發生在哪一類場所", ("場所的類別", "占全部接觸關係的比率", "其中緊密接觸", "其中偶然接觸", "只來自這一類的比率"), [(n, *v) for n, v in zip(CATEGORY_ZH, share)]))
    for k, col, mark in both:                              # (b) 鄰居的平均關係數
        n, sx, sy = (sum(x[k]["鄰居"][j] for x in S) for j in range(3))
        ok = n > 0
        b.plot(sx[ok] / n[ok], sy[ok] / n[ok], marker=mark, ms=4.2, lw=1.6, color=col, label=KIND[k], zorder=3)
        b.axhline(np.mean([x[k]["異質性"] for x in S]), color=col, lw=1.1, ls=(0, (5, 3)), zorder=1)
        shown.append((f"(b) {KIND[k]}", ("關係數的下界", "關係數的上界", "節點數", "平均關係數", "鄰居的平均關係數"),
                      [(int(lo), int(up), int(m), u / m, v / m) for lo, up, m, u, v in zip(EDGES, np.r_[EDGES[1:] - 1, EDGES[-1]], n, sx, sy) if m]))
    b.set_xscale("log")
    b.set_yscale("log")
    b.xaxis.set_major_formatter(PLAIN)
    b.set_yticks([50, 100, 200, 500], ["50", "100", "200", "500"])
    b.yaxis.set_minor_formatter(NullFormatter())
    label(b, "(b) 鄰居的平均關係數", "本身的關係數", "鄰居的平均關係數", "both")
    b.legend(frameon=False, fontsize=9.0, loc="lower left")
    for j, (k, col, _) in enumerate(both):                 # (c) 距離
        n = sum(x[k]["距離"] for x in S)
        y, top = n / n.sum(), int(np.flatnonzero(n).max())
        c.bar(np.arange(1, top + 1) + (j - 0.5) * 0.4, y[1:top + 1], width=0.37, color=col, label=KIND[k], zorder=2)
        shown.append((f"(c) {KIND[k]}", ("相隔的步數", "抽樣的對數", "比率"), [(q, int(n[q]), y[q]) for q in range(1, top + 1)]))
    c.set_xticks(range(1, 9))
    c.yaxis.set_major_formatter(PERCENT)
    label(c, "(c) 兩個節點相隔幾步", "相隔的步數", "占抽樣對數的比率")
    c.legend(frameon=False, fontsize=9.0, loc="upper right")
    for k, col, _ in both:                                 # (d) 核數
        v, y = tail(pooled([x[k]["核數"] for x in S]))
        d.plot(v, y, color=col, lw=2.1, label=KIND[k])
        shown.append((f"(d) {KIND[k]}", ("核數", "核數不小於該值的節點比率"), list(zip(v.tolist(), y.tolist()))))
    curve, at, lines = np.mean([x["移除"] for x in S], axis=0), 0, []      # (e) 移除人與關閉場所
    for k, col, _ in both:
        for order, ls, name in ((ORDERS[0], "-", "依接觸人數" if k == "P" else "依到場人數"), (ORDERS[1], (0, (5, 3)), "隨機")):
            y = curve[at:at + len(FRACTIONS[k])]
            at += len(y)
            e.plot(FRACTIONS[k], y, color=col, lw=2.1, ls=ls, label=f"{TARGET[k]}，{name}")
            lines.append((f"(e) {TARGET[k]}，{name}", ("移除或關閉的比率", "最大連通群體占人口的比率"), list(zip(FRACTIONS[k].tolist(), y.tolist()))))
    e.axhline(0.5, color=GRID, lw=1.0, zorder=1)
    e.set_ylim(0, 1.34)                                    # 上方留白放圖例，以免蓋住曲線
    e.set_yticks(np.arange(0, 1.01, 0.2))
    e.xaxis.set_major_formatter(PERCENT)
    e.yaxis.set_major_formatter(PERCENT)
    label(e, "(e) 移除人或關閉場所之後", "移除的人或關閉的場所所占比率", "最大連通群體占人口的比率", "both")
    e.legend(frameon=False, fontsize=8.4, loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.8)
    shown += lines
    for q, (name, col) in enumerate(zip(CATEGORY_ZH, (BLUE, GREEN, PURPLE, ORANGE))):      # (f) 各類場所的相鄰場所數
        v, y = tail(pooled([x["類別"][q] for x in S]))
        f.plot(v, y, color=col, lw=2.1, label=name)
        shown.append((f"(f) {name}", ("相鄰場所數", "相鄰場所數不小於該值的場所比率"), list(zip(v.tolist(), y.tolist()))))
    for ax, title, xl, yl in ((d, "(d) 核數的分布", "核數", "核數不小於橫軸的節點比率"), (f, "(f) 各類場所的相鄰場所數", "相鄰場所數", "相鄰場所數不小於橫軸的場所比率")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(PLAIN)
        ax.yaxis.set_major_formatter(PERCENT)
        label(ax, title, xl, yl, "both")
        ax.legend(frameon=False, fontsize=9.0, loc="lower left")
    save(fig, "structure")
    keep("structure", f"{len(S)}個10,000人的網絡，由sminet以預設參數生成，種子為0至{len(S) - 1}，與verification/robustness.py的基準網絡相同；各網絡合併計算", *shown)
    half = lambda rows: next((round(v, 4) for v, z in rows if z < 0.5), None)
    at = lambda rows, v: round(min(rows, key=lambda r: abs(r[0] - v))[1], 4)
    print("圖17：場合（占比、緊密、偶然、只來自這一類，%）", np.round(100 * share, 2).tolist(), "兩類以上", round(100 * (1 - share[:, 3].sum()), 3))
    print("圖17：降到一半以下", {r[0]: half(r[2]) for r in lines}, "移除或關閉30%時", {r[0]: at(r[2], 0.3) for r in lines})
    print("圖17：最大核數等於最大場所人數減1的網絡比率", np.mean([x["P"]["最大核數"] == x["最大場所"] - 1 for x in S]),
          "各類場所的平均相鄰場所數", [round(float((np.arange(len(v)) * v).sum() / v.sum()), 2) for v in (pooled([x["類別"][q] for x in S]) for q in range(4))])


# ---------------- 政策情境 ----------------
FIELDS = ("受影響的人數", "取消的人次", "取消的人次占非根分身點的比例", "接觸對數", "平均接觸度", "接觸度的中位數", "緊密接觸度的平均", "度的異質性 ⟨d²⟩/⟨d⟩", "最大連通分量占人口的比例",
          "未滿15歲的平均接觸度", "15至64歲的平均接觸度", "65歲以上的平均接觸度")      # 圖表層的measure()所回傳的指標，依此次序取用
SEVEN = "七項同時實施"


def scenario(seed):
    """第3.7節所用的一個網絡在各情境下的接觸結構：不採取措施、14項政策各自實施，以及程式預設勾選的七項同時實施。網絡與第3.6節相同；有隨機成分的政策在每個網絡各抽一次，亂數隨種子而異。"""
    w, _ = generate(p, N, seed)
    s = SimpleNamespace(world=w)
    keep = masks(s, {q.key: q.default for q in POLICIES}, seed)
    rows = [measure(s, np.ones(len(w.mi), bool)), *(measure(s, keep[q.key]) for q in POLICIES), measure(s, np.logical_and.reduce([keep[k] for k in DEFAULT]))]
    return np.array([[r[k] for k in FIELDS] for r in rows], float)


@lru_cache(maxsize=1)
def scenarios(networks=400):
    """networks個基準網絡在各情境下的指標，{指標: 陣列（網絡×情境）}；另含接觸關係的減幅與每取消一個分身點所減少的接觸關係。圖18與表15共用，因此只算一次。"""
    with Pool() as pool:
        X = np.array(pool.map(scenario, range(networks), chunksize=2))
    V = {k: X[:, :, j] for j, k in enumerate(FIELDS)}
    V["減幅"] = 1 - V["接觸對數"] / V["接觸對數"][:, :1]
    V["效率"] = (V["接觸對數"][:, :1] - V["接觸對數"]) / np.where(V["取消的人次"] > 0, V["取消的人次"], np.nan)
    return V


def scenario_names(mark=""):
    """各情境的名稱：編號與表14相同；mark加在七項同時實施之前。"""
    return ["不採取措施", *(f"{j}　{q.name}" for j, q in enumerate(POLICIES, 1)), f"{mark}{SEVEN}"]


def fig_policy():
    """圖18：政策情境下的接觸結構，取400個基準網絡。"""
    V = scenarios()
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # 不採取措施沒有效率可言，該欄全為缺值
        m = {k: np.nanmean(v, axis=0) for k, v in V.items()}
    names, level = scenario_names("＊　"), ["", *(q.group for q in POLICIES), "同時"]
    y = -np.r_[0, 1.6 + np.arange(7), 9.2 + np.arange(7), 16.8]      # 由上而下：不採取措施、場所層級、個人層級、同時實施，各組之間留白
    face = [{"": "none", "場所": INK, "個人": MID, "同時": "white"}[g] for g in level]
    edge = [{"": "none", "場所": INK, "個人": MID, "同時": INK}[g] for g in level]
    fig = plt.figure(figsize=(13.2, 5.9))
    g = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.52, 1.5], wspace=0.09)
    a, b, c, d = (fig.add_subplot(g[0, j]) for j in (0, 1, 2, 4))
    for ax, key, title, xl in ((a, "減幅", "(a) 接觸關係的減幅", "相對於不採取措施"), (c, "最大連通分量占人口的比例", "(c) 最大連通群體", "占人口的比率")):
        ax.barh(y, m[key], height=0.62, color=[PALE[MID] if ax is c else "none", *face[1:]], edgecolor=[MID if ax is c else "none", *edge[1:]], linewidth=0.9, zorder=2)      # 不採取措施只在(c)有長條
        for v, q in list(zip(m[key], y))[ax is a:]:
            ax.annotate(f"{100 * v:.1f}%", (v, q), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8.2, color=SOFT)
        ax.set_xlim(0, 1.22)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PERCENT)
        label(ax, title, xl, "", "x")
    for key, name, mark, col in (("平均接觸度", "平均", "o", INK), ("接觸度的中位數", "中位數", "D", SOFT), ("緊密接觸度的平均", "緊密接觸", "^", BLUE)):
        b.plot(m[key], y, mark, ms=5.2, color=col, label=name, zorder=3)
    b.set_xscale("log")
    b.set_xlim(1.6, 130)
    b.set_xticks([2, 5, 10, 20, 50, 100])
    b.xaxis.set_major_formatter(PLAIN)
    b.xaxis.set_minor_formatter(NullFormatter())
    label(b, "(b) 接觸人數", "接觸人數（對數刻度）", "", "both")
    b.legend(frameon=False, fontsize=8.6, loc="lower right", labelspacing=0.25, handletextpad=0.2, borderaxespad=0.1)
    for ax in (a, b, c):
        ax.set_yticks(y, names if ax is a else [""] * len(y), fontsize=9)
        ax.set_ylim(y[-1] - 0.75, 0.75)
        ax.tick_params(axis="y", length=0)
    x, z = m["取消的人次占非根分身點的比例"], m["減幅"]
    d.plot([0, 1], [0, 1], color=GRID, lw=1.1, ls=(0, (5, 3)), zorder=1)
    for g_, mark, col, fill, name in (("場所", "o", INK, INK, "場所層級"), ("個人", "s", MID, MID, "個人層級"), ("同時", "D", INK, "white", SEVEN)):
        pick = [j for j, v in enumerate(level) if v == g_]
        d.plot(x[pick], z[pick], mark, ms=6.2, color=col, mfc=fill, mew=1.1, label=name, zorder=3)
    spot = {1: (-6, 6), 9: (6, 5), 13: (0, 8)}             # 左下角的點相鄰，個別指定編號的位置
    for j in range(1, len(x)):                             # 其餘的編號交替標在點的右上與右下，相鄰的點才分得開
        dx, dy = spot.get(j, (5, 4 if j % 2 else -11))
        d.annotate("＊" if j == len(x) - 1 else str(j), (x[j], z[j]), xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left" if dx else "center", fontsize=8.8, color=INK)
    d.set_xlim(0, 1.06)
    d.set_ylim(0, 1.06)
    d.xaxis.set_major_formatter(PERCENT)
    d.yaxis.set_major_formatter(PERCENT)
    label(d, "(d) 代價與效果", "取消的分身點占非根分身點的比率", "接觸關係的減幅", "both")
    d.legend(frameon=False, fontsize=8.8, loc="lower right")
    save(fig, "policy")
    n = len(V["減幅"])
    keep("policy", f"{n}個10,000人的網絡，由sminet以預設參數生成，種子為0至{n - 1}，與verification/robustness.py的基準網絡相同；數值為各網絡的平均，政策由sminet/charts/policy.py計算",
         ("(a)至(c) 各情境", ("情境", "接觸關係的減幅", "平均接觸人數", "接觸人數中位數", "緊密接觸人數", "最大連通群體占人口的比率"),
          [(s, *(float(m[k][j]) for k in ("減幅", "平均接觸度", "接觸度的中位數", "緊密接觸度的平均", "最大連通分量占人口的比例"))) for j, s in enumerate(scenario_names())]),
         ("(d) 代價與效果", ("情境", "層級", "取消的分身點占非根分身點的比率", "接觸關係的減幅"), [(s, f"{v}層級" if v in ("場所", "個人") else "", float(x[j]), float(z[j])) for j, (s, v) in enumerate(zip(scenario_names(), level)) if j]))


# ---------------- 驗證與穩固性 ----------------
def fig_validation():
    """圖19：參數反推與調查對照。"""
    est = results("驗證結果")["9 參數回復"]["估計"]
    base = results("穩固性結果")["基準"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 3.9), gridspec_kw=dict(wspace=0.24))
    name = {"alpha（非業務員）": "造訪指數，非業務員", "alpha（業務員）": "造訪指數，業務員", "beta": "容量指數", "gamma": "偏好依附指數", "mu（一般上班族）": "上班族固定去處參數"}
    for j, (k, v) in enumerate(list(est.items())[::-1]):
        m, se, true = map(float, re.match(r"([\d.]+)±([\d.]+)（真值([\d.]+)", v).groups())
        a.errorbar(m / true, j, xerr=1.96 * se / true, fmt="o", color=BLUE, capsize=3, ms=6, lw=1.6)
        a.text(1.087, j, f"{m:.3f}（設定{true:g}）", va="center", fontsize=8.8, color=SOFT)
    a.axvline(1, color=ORANGE, lw=1.6, ls="--")
    part = [(name[k], *map(float, re.match(r"([\d.]+)±([\d.]+)（真值([\d.]+)", v).groups())) for k, v in est.items()]
    a.set_yticks(range(len(est)), [name[k] for k in list(est)[::-1]])
    a.set_xlim(0.89, 1.17)
    label(a, "(a) 由生成的網絡反推參數", "估計值÷設定值", "", "x")
    v = [base[k]["平均"] for k in ("未外出", "造訪1處", "造訪2處以上", "造訪2處", "造訪3處", "造訪4處以上")]
    e = [2 * base[k]["標準差"] for k in ("未外出", "造訪1處", "造訪2處以上", "造訪2處", "造訪3處", "造訪4處以上")]
    b.bar(np.arange(6) - 0.2, v, 0.36, yerr=e, color=BLUE, label="模型（±2個標準差）", error_kw=dict(lw=1.1, capsize=2.5, ecolor=INK))
    survey = ((0.266,) * 2, (0.535,) * 2, (0.199,) * 2, (0.062, 0.150), (0.038, 0.088), (0.011, 0.049))
    for j, (lo, hi) in enumerate(survey):
        if lo == hi:
            b.bar(j + 0.2, hi, 0.36, color=MID, label="2022年調查" if j == 0 else None)
        else:
            b.bar(j + 0.2, hi - lo, 0.36, bottom=lo, color="#dddddd", edgecolor=MID, lw=1, hatch="///", label="調查的可能範圍" if j == 3 else None)
    b.axvline(2.5, color=LIGHT.axis, lw=0.8, ls=":")
    b.set_xticks(range(6), ["0", "1", "2以上", "2", "3", "4以上"])
    label(b, "(b) 15歲以上當天造訪的場所數", "住處以外的場所數", "占15歲以上人口")
    b.yaxis.set_major_formatter(PERCENT)
    b.legend(frameon=False, fontsize=9)
    save(fig, "validation")
    keep("validation", "(a)為verification/驗證結果.json，由1個20,000人的網絡反推；(b)的模型為verification/穩固性結果.json（400個10,000人的網絡），調查由MOTC（2023）換算",
         ("(a) 參數反推", ("參數", "估計值", "標準誤", "設定值", "估計值÷設定值", "誤差線（95%信賴區間的半寬÷設定值）"), [(s, m, se, true, m / true, 1.96 * se / true) for s, m, se, true in part]),
         ("(b) 占15歲以上人口的比率", ("住處以外的場所數", "模型的平均", "誤差線（2個標準差）", "調查，下限", "調查，上限"), [(s, x, y, *z) for s, x, y, z in zip(("0", "1", "2以上", "2", "3", "4以上"), v, e, survey)]))


def fig_sensitivity():
    """圖20：逐一改變假設參數時，四項結果相對於預設值的倍數。"""
    R = results("穩固性結果")
    keys = ("平均接觸人數", "接觸人數中位數", "緊密接觸人數", "最大連通群體")
    order = sorted(R["逐一改變"], key=lambda n: max(abs(np.log(R["逐一改變"][n][s]["平均接觸人數"][0] / R["預設"]["平均接觸人數"][0])) for s in "低高"))
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 7.6), sharey=True, gridspec_kw=dict(wspace=0.09))
    for ax, k, s in zip(axes, keys, "abcd"):
        ref = R["預設"][k][0]
        for j, n in enumerate(order):
            v = R["逐一改變"][n]
            lo, hi = v["低"][k][0] / ref, v["高"][k][0] / ref
            ax.plot([lo, hi], [j, j], color="#c4c4c4", lw=2.4, zorder=1)
            ax.scatter(lo, j, s=38, color=BLUE, marker="o", zorder=3, edgecolor="white", lw=0.8)
            ax.scatter(hi, j, s=40, color=ORANGE, marker="s", zorder=3, edgecolor="white", lw=0.8)
        ax.axvline(1, color=INK, lw=1, zorder=0.5)
        ax.set_xscale("log")
        ax.set_xlim(0.45, 2.9)
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        label(ax, f"({s}) {k}", "相對於預設值的倍數", "", "x")
    f = lambda x: f"{x:g}"
    axes[0].set_yticks(range(len(order)), [f"{n}　{f(R['逐一改變'][n]['範圍'][0])}–{f(R['逐一改變'][n]['範圍'][1])}" if n != "外出率（增減）" else "外出率　−0.05至＋0.05" for n in order], fontsize=9)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=0, ms=6, label="參數取低值"), Line2D([], [], color=ORANGE, marker="s", lw=0, ms=6, label="參數取高值")], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.035), fontsize=9.6)
    save(fig, "sensitivity")
    one = R["逐一改變"]
    keep("sensitivity", "verification/穩固性結果.json，由verification/robustness.py產生；每種設定為24個10,000人網絡的平均", ("逐一改變一個調整量", ("參數", "低值", "高值", *(f"({s}) {k}：{z}" for s, k in zip("abcd", keys) for z in ("預設", "低值時", "高值時", "低值時÷預設", "高值時÷預設"))),
         [(n, *one[n]["範圍"], *(x for k in keys for a, b, c in [(R["預設"][k][0], one[n]["低"][k][0], one[n]["高"][k][0])] for x in (a, b, c, b / a, c / a))) for n in order[::-1]]))


def fig_global():
    """圖21：同時改變22個調整量時的偏等級相關係數。"""
    R = results("穩固性結果")["全域"]
    keys = ("平均接觸人數", "接觸人數中位數", "緊密接觸人數", "最大連通群體", "前20%的接觸占比", "業務員占超級節點", "群聚係數")
    names = list(next(iter(R["偏等級相關"].values())))
    A = np.array([[R["偏等級相關"][k][n] for k in keys] for n in names])
    order = np.argsort(-np.abs(A).max(1))
    cmap = LinearSegmentedColormap.from_list("d", ["#b8461a", "#f3b08c", "#f3f3f3", "#8fbaf0", "#1453a3"])
    fig, ax = plt.subplots(figsize=(9.4, 8.6))
    im = ax.imshow(A[order], cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i, a in enumerate(order):
        for j in range(len(keys)):
            v = A[a, j]
            if abs(v) >= 0.2:
                ax.text(j, i, f"{v:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=9, color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(len(keys)), [k.replace("人數中位數", "人數\n中位數").replace("的接觸占比", "的\n接觸占比").replace("占超級節點", "占\n超級節點").replace("平均接觸", "平均\n接觸").replace("緊密接觸", "緊密\n接觸").replace("最大連通", "最大\n連通") for k in keys], fontsize=9)
    f = lambda x: f"{x:g}".replace("-", "−")
    ax.set_yticks(range(len(order)), [f"{names[a]}　{f(R['範圍'][names[a]][0])}至{f(R['範圍'][names[a]][1])}" for a in order], fontsize=9)
    ax.tick_params(length=0, colors=SOFT)
    ax.xaxis.tick_top()
    for z in ax.spines.values():
        z.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8.4, colors=SOFT)
    bar.set_label("偏等級相關係數", fontsize=9, color=SOFT)
    save(fig, "global")
    keep("global", "verification/穩固性結果.json，由verification/robustness.py產生；1,500組拉丁超立方抽樣", ("偏等級相關係數", ("參數", "抽樣下限", "抽樣上限", *keys), [(names[a], *R["範圍"][names[a]], *A[a]) for a in order]))


def fig_scale():
    """圖23：人口規模與重複次數的影響。"""
    R = results("穩固性結果")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 3.9), gridspec_kw=dict(wspace=0.24))
    n = [int(x) for x in R["規模"]]
    style = (("平均接觸人數", ORANGE, "s", "-"), ("接觸人數中位數", BLUE, "o", "-"), ("緊密接觸人數", GREEN, "^", "--"), ("最大連通群體", INK, "D", ":"))
    grow = []
    for k, c, m, ls in style:
        v = np.array([R["規模"][str(x)][k][0] for x in n]) / R["規模"]["10000"][k][0]
        e = np.array([R["規模"][str(x)][k][1] for x in n]) / R["規模"]["10000"][k][0]
        a.errorbar(n, v, 1.96 * e, color=c, marker=m, ls=ls, ms=6, lw=1.8, capsize=2.5, label=k)
        grow += [(k, x, y, 1.96 * z) for x, y, z in zip(n, v, e)]
    a.set_xscale("log")
    a.set_xticks(n, [f"{x:,}" for x in n])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_ylim(0.5, 1.15)
    label(a, "(a) 人口規模", "人口", "相對於10,000人的倍數")
    a.legend(frameon=False, fontsize=9, loc="lower right")
    t = np.arange(1, 401)
    for k, c, _, ls in style[:3]:
        v = R["基準"][k]
        b.plot(t, 1.96 * v["標準差"] / v["平均"] / t ** 0.5, color=c, lw=2, ls=ls, label=k)
    b.axhline(0.02, color=SOFT, lw=1, ls=":")
    b.text(1.05, 0.0212, "±2%", fontsize=8.8, color=SOFT)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xticks([1, 3, 10, 30, 100, 400], ["1", "3", "10", "30", "100", "400"])
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_yticks([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    b.yaxis.set_minor_formatter(NullFormatter())
    label(b, "(b) 重複次數", "平均所用的網絡數", "95%信賴區間半寬÷平均數", "both")
    b.yaxis.set_major_formatter(PERCENT)
    b.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, "scale")
    keep("scale", "verification/穩固性結果.json，由verification/robustness.py產生", ("(a) 相對於10,000人的倍數", ("指標", "人口", "倍數", "誤差線（95%信賴區間的半寬）"), grow),
         ("(b) 95%信賴區間半寬÷平均數", ("平均所用的網絡數", *(k for k, *_ in style[:3])), [(x, *(1.96 * R["基準"][k]["標準差"] / R["基準"][k]["平均"] / x ** 0.5 for k, *_ in style[:3])) for x in t]))


def degrees(a):
    """一個對照模型的全部接觸人數；name為「隨機重接」時，保留兩側分身點數而重接。"""
    from verification import robustness as rb
    name, seed = a
    if name != "隨機重接":
        w, _ = generate(rb.CONTROL[name], N, seed)
        return relations.contact_degree(relations.contacts(w))
    w, _ = generate(p, N, seed)
    e = np.random.default_rng([99, seed]).permutation(w.me)
    keep = np.unique(np.c_[w.mi, e], axis=0)              # 極少數的重複連線直接合併，不影響圖形
    X = rb.sparse.csr_matrix((np.ones(len(keep), np.int32), (keep[:, 0], keep[:, 1])), shape=(w.N, w.M))
    return relations.contact_degree(rb.sparse.triu(X @ X.T, 1).tocsr())


def fig_controls(networks=24):
    """圖22：移除或替換機制後的接觸人數分布。"""
    style = (("完整模型", INK, "-", 2.6), ("無偏好依附", BLUE, "--", 2), ("容量相同", GREEN, "-.", 2), ("隨機重接", ORANGE, ":", 2.6))
    with Pool() as pool:
        D = pool.map(degrees, [(n, s) for n, *_ in style for s in range(networks)], chunksize=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 4), gridspec_kw=dict(wspace=0.24))
    curve = []
    for j, (n, c, ls, lw) in enumerate(style):
        x = np.sort(np.concatenate(D[j * networks:(j + 1) * networks]))
        m = len(x)
        a.plot(x[x > 0], ((m - np.arange(m)) / m)[x > 0], color=c, ls=ls, lw=lw, label=n)
        b.plot(np.linspace(0, 1, m), x.cumsum() / x.sum(), color=c, ls=ls, lw=lw, label=n)
        k = survival(x)
        people = np.cumsum([y for _, y, _ in k])
        curve.append((n, ("接觸人數", "人數", "(a) 不小於該接觸人數的比率", "(b) 累計的人口", "(b) 累計的接觸"), [(*z, (i - 1) / (m - 1), y) for z, i, y in zip(k, people, x.cumsum()[people - 1] / x.sum())]))
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_ylim(3e-6, 1.6)
    a.xaxis.set_major_formatter(ScalarFormatter())
    label(a, "(a) 接觸人數的分布", "接觸人數", "接觸人數不小於橫軸的比率", "both")
    a.yaxis.set_major_formatter(PERCENT)
    a.legend(frameon=False, fontsize=9.3, loc="lower left")
    b.plot([0, 1], [0, 1], color=LIGHT.axis, lw=1)
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    label(b, "(b) 接觸的集中程度", "由接觸最少者累計的人口", "累計的接觸", "both")
    b.xaxis.set_major_formatter(PERCENT)
    b.yaxis.set_major_formatter(PERCENT)
    b.legend(frameon=False, fontsize=9.3, loc="upper left")
    save(fig, "controls")
    keep("controls", f"各模型{networks}個10,000人的網絡，種子為0至{networks - 1}；對照模型的設定見verification/robustness.py。(b)的累計值列至每一個接觸人數的最後一人，同一接觸人數之內為直線", *curve)


# ---------------- 表格 ----------------
def grid(head, align, rows):
    """Markdown表格。align以l、r、c表示各欄對齊方式，後接相對欄寬，例如l12。"""
    line = lambda c: "| " + " | ".join(map(str, c)) + " |"
    mark = {"l": lambda n: ":" + "-" * n, "r": lambda n: "-" * n + ":", "c": lambda n: ":" + "-" * n + ":"}
    return "\n".join([line(head), "|" + "|".join(mark[a[0]](int(a[1:] or 5)) for a in align) + "|", *map(line, rows)])


pc = lambda x, d=1: f"{100 * x:.{d}f}"


def table_roles():
    """表4。"""
    share = role_shares()
    where = {CH: "—", ST: "班級；部分另有補習班", TE: "班級；91.7%另有部門", WK: "0、1或2個職場", FW: "1個職場", HM: "—", EL: "—", SE: "—", NU: "托嬰中心或保母家", DC: "日照中心", IN: "—", CG: "長照、矯正、補習、托嬰或日照單元", OW: "—（在家工作）"}
    rows = []
    for r in range(NR):
        out = [TYPE_ZH[x] for x in OPEN if x not in p.random_types(r)]
        no = "全部（不外出）" if r == IN else ("、".join(out) or "—") + ("；另可拜訪部門" if r == FW else "")
        a, b = p.role_bands(r)[0], p.role_bands(r)[-1]
        a = max(a, 4) if r == IN else a                   # 15至19歲的機構居住率為0
        age = "0–5" if b == 0 else f"{BANDS[a].split('-')[0].rstrip('+')}{'以上' if b == 13 else '–' + BANDS[b].split('-')[1]}"
        rate = "0" if r == IN else pc(p.out_p[r])
        rows.append([ROLE_ZH[r], age, where[r], rate, no, pc(share[r], 2 if share[r] < 0.02 else 1)])
    keep("表4", "24個10,000人的網絡，由sminet以預設參數生成，種子為0至23；外出率見表23", ("未取整的數值", ("角色", "外出率", "占人口"), [(ROLE_ZH[r], p.out_p[r], share[r]) for r in range(NR)]))
    return "**表4　角色及其固定去處、外出率與不可造訪的開放場所。**\n\n" + grid(["角色", "年齡", "住處以外的固定去處", "外出率（%）", "不可造訪的開放場所", "占人口（%）"], ["l9", "l6", "l14", "r7", "l12", "r6"], rows) + \
        "\n\n註：未滿15歲的學生外出率為100.0%。占人口為24個10,000人網絡的平均，是模型的結果。居家成人指15至64歲未就學也未就業者；就業的長者依職業分類。教師、照顧人員與自家經營者的年齡限制，以及餐酒館、溜冰館與社團的限制，為本文的假設。"


def table_ages():
    """表7。"""
    rows = [[s.replace("-", "–").replace("65+", "65以上"), f"{p.age_w[i]:,.1f}", pc(p.stu_p[i]), pc(p.emp_p[i]), pc(p.ltc_p[i], 2), pc(p.jail_p[i], 2)] for i, s in enumerate(BANDS)]
    keep("表7", "見表23的q^age、p^stu、p^emp、p^ltc與p^jail", ("未取整的數值", ("年齡", "人口（千人）", "就學機率", "就業機率", "長照機構居住機率", "矯正機關收容機率"), [(s, p.age_w[i], p.stu_p[i], p.emp_p[i], p.ltc_p[i], p.jail_p[i]) for i, s in enumerate(BANDS)]))
    return "**表7　各年齡組的人口與機率參數。**\n\n" + grid(["年齡", "人口（千人）", "就學率（%）", "就業率（%）", "長照機構（%）", "矯正機關（%）"], ["l8", "r8", "r8", "r8", "r8", "r8"], rows) + \
        "\n\n註：就業率只適用於非學生。學制依年齡決定：0至5歲為幼兒園，6至11歲為國小，12至14歲為國中，15至19歲有63.7%為高中職、36.3%為大專，20歲以上為大專。"


def table_units():
    """表8。"""
    c, u = p.class_size, p.unit_size
    rows = [["班級", f"幼兒園{c[0]:g}、國小{c[1]:g}、國中{c[2]:g}、高中職{c[3]:g}、大專{c[4]:g}", "全部學生", "教師1名", "官方；幼兒園與大專為假設"],
            ["補習班", f"{u[3]:g}", f"國小{pc(p.cram_p[1])}%、國中{pc(p.cram_p[2])}%、高中職{pc(p.cram_p[3])}%", "照顧人員1名", "假設，參考法定標準"], ["宿舍寢室", f"{u[0]:g}", f"大專學生的{pc(p.dorm_p)}%", "無", "假設"],
            ["長照寢室", f"{u[1]:g}", "長照住民", "照顧人員1名", "假設，參考法定標準"], ["矯正舍房", f"{u[2]:g}", "矯正機關收容人", "照顧人員1名", "假設，參考戒護人力比"],
            ["托嬰中心", f"{u[4]:g}", f"未就學幼兒的{pc(p.nursery_p)}%", "照顧人員1名", "假設，參考法定標準"], ["保母家", f"{u[5]:g}", f"未就學幼兒的{pc(p.sitter_p)}%", "保母1名（步驟8）", "官方換算"],
            ["日照中心", f"{u[6]:g}", f"未就業且與人同住的長者{pc(p.daycare_p, 2)}%", "照顧人員1名", "假設，參考法定標準"]]
    return "**表8　班級、寢室與照顧單元。**\n\n" + grid(["單元", "設定的平均人數", "成員", "負責人", "平均人數的依據"], ["l8", "l16", "l16", "l11", "l13"], rows) + "\n\n註：平均人數不含負責人。補習班包含安親班，其成員為該學制學生參加的比率。附錄A的場所編號依宿舍、長照、矯正、班級、補習、托嬰、日照的次序，與本表的列序不同。"


def table_venues():
    """表9。"""
    n, k = 24, np.zeros(21)
    for s in range(n):
        w, _ = generate(p, N, s)
        k += np.bincount(public_type(w), minlength=21) / n
    tot = k[list(OPEN)].sum()
    rows = [[TYPE_ZH[t], w, pc(w / sum(p.type_w)), f"{lo}–{hi:,}", f"{k[t]:.1f}", pc(k[t] / tot)] for t, w, (lo, hi) in zip(OPEN, p.type_w, p.type_rng)]
    keep("表9", "24個10,000人的網絡，由sminet以預設參數生成，種子為0至23；權重與容量範圍見表24", ("未取整的數值", ("型別", "占權重", "平均數量", "實際占比"), [(TYPE_ZH[t], w / sum(p.type_w), k[t], k[t] / tot) for t, w in zip(OPEN, p.type_w)]))
    return "**表9　開放場所的型別、權重與容量範圍。**\n\n" + grid(["型別", "權重", "占權重（%）", "一日容量範圍", "一萬人網絡的平均數量", "實際占比（%）"], ["l8", "r5", "r7", "r9", "r11", "r8"], rows) + \
        "\n\n註：權重與容量範圍皆為假設。數量為24個10,000人網絡的平均，包含設在住家的商店；每個網絡共250個開放場所。"


def table_limits():
    """表11。"""
    from math import floor
    from sminet.core.structure import dec
    rows, used = [], []
    for r in range(NR):
        if p.out_p[r] == 0:
            continue
        for f in range(p.f_lo[r], p.f_hi[r] + 1):
            v = [max(0, floor((dec(p.budget(r, d)) - dec(p.q_min[d]) * sum(p.weights(r, d)[:f])) / dec(p.q_min[d]))) for d in range(3)]
            m = kmax(p, r, f)
            assert m == min(v)
            used.append((ROLE_ZH[r], f - 1, *(float(y) for d in range(3) for y in (dec(p.budget(r, d)), sum(p.weights(r, d)[:f]), dec(p.q_min[d])))))
            rows.append([ROLE_ZH[r], f - 1, *v, m, "、".join(n for n, x in zip(("時間", "體力", "金錢"), v) if x == m)])
    keep("表11", "依式（11）由表24的參數計算", ("計算所用的數值", ("角色", "住處以外的固定去處", *(f"{n}的{s}" for n in ("時間", "體力", "金錢") for s in ("預算b", "固定去處的權重合計W", "每次造訪的最小量q"))), used))
    return "**表11　各角色的隨機造訪上限。**\n\n" + grid(["角色", "住處以外的固定去處，$`f-1`$", "時間容許", "體力容許", "金錢容許", "上限", "決定上限的資源"], ["l11", "r7", "r7", "r7", "r7", "r5", "l10"], rows) + \
        "\n\n註：時間預算為1天；其餘的權重與預算見附錄B。體力與金錢沒有實證單位。"


def table_internal():
    """表16。"""
    V = {k.split(" ")[0]: v for k, v in results("驗證結果").items() if k != "程式指紋"}
    M = results("量測結果")["第三套實作"]
    n = lambda x: f"{x:,}"
    rows = [["規則與程式的對應", "數學規範的69條條文、47個參數與18項共用常數，逐項比對", "全部相同"],
            ["公理判定的窮舉", f"2人與3場所的{n(V['3']['結構總數'])}個結構", "兩套判定無一不同"],
            ["公理判定的抽樣", f"{n(V['5']['結構數'])}個隨機擾動的結構", "兩套判定無一不同；18條公理都曾被觸發"],
            ["正式程式與字面實作", f"{n(V['6']['案例數'])}組參數、人口與種子，人口1至400", f"{n(V['6']['可行案例'])}組逐一相同，{V['6']['兩者皆判不可行']}組同時判為不可行"],
            ["極端參數", f"{n(V['6b']['參數組數'])}組合法但極端的參數", f"{n(V['6b']['逐元素相同且滿足全部公理'])}組逐一相同且滿足公理，{V['6b']['不可行']}組不可行，沒有異常"],
            ["正式程式與第三套實作", f"{M['案例數']}組人口與種子，人口1至10,000，預設參數", f"{M['相同']}組逐一相同，{M['同為不可行']}組同時判為不可行"],
            ["注入錯誤", f"{V['11']['被偵測之錯誤'].split('/')[1]}種刻意的程式錯誤", "全部被發現"],
            ["選擇機率", f"3名訪客與4個場所，{V['10']['結果種類']}種結果的精確機率對{n(V['10']['模擬次數'])}次模擬", f"卡方檢定p＝{V['10']['卡方p值']:.2f}"]]
    keep("表16", "verification/驗證結果.json與verification/量測結果.json，由verify.py與measure.py產生")
    return "**表16　內部驗證的方法與結果。**\n\n" + grid(["檢測", "範圍", "結果"], ["l10", "l22", "l20"], rows)


def table_survey():
    """表17。"""
    B = results("穩固性結果")["基準"]
    f = lambda k: [pc(B[k]["平均"]), pc(B[k]["標準差"])]
    rows = [["未外出", *f("未外出"), "26.6", "0"], ["1個", *f("造訪1處"), "53.5", "1至2"], ["2個以上", *f("造訪2處以上"), "19.9", "3以上"], ["　2個", *f("造訪2處"), "6.2–15.0", "3，或3至4"], ["　3個", *f("造訪3處"), "3.8–8.8", "4，或5至6"], ["　4個以上", *f("造訪4處以上"), "1.1–4.9", "5以上，或7以上"]]
    keep("表17", "模型為verification/穩固性結果.json，由verification/robustness.py產生；調查由MOTC（2023）換算", ("未取整的數值", ("造訪的場所數", "模型的平均", "模型的標準差"), [(k, B[k]["平均"], B[k]["標準差"]) for k in ("未外出", "造訪1處", "造訪2處以上", "造訪2處", "造訪3處", "造訪4處以上")]))
    return "**表17　造訪場所數與2022年民眾日常使用運具狀況調查的比較。**\n\n" + grid(["造訪的場所數", "模型（%）", "標準差", "調查（%）", "對應的旅次數"], ["l10", "r8", "r7", "r9", "l12"], rows) + \
        "\n\n註：15歲以上，模型排除機構住民，取400個10,000人的網絡。調查數據出自MOTC（2023）。旅次包含回程：前一數字假設連續造訪後才回家，後一數字假設每次造訪後都先回家；兩個以上的合計與此假設無關。"


REWRITE = {"未外出": (26.08, 0.51), "造訪1處": (51.59, 0.55), "造訪2處以上": (22.34, 0.43), "當天固定分身點": (1.626, 0.006), "隨機分身點": (0.735, 0.017), "場所總數": (4538.9, 48.0), "平均接觸人數": (88.39, 9.54), "接觸人數中位數": (24.27, 0.64),
           "緊密接觸人數": (11.745, 0.24), "禁止外出時接觸人數": (2.471, 0.033), "最大連通群體": (96.16, 0.26), "群聚係數": (0.708, 0.014), "平均路徑長度": (3.013, 0.040)}      # 獨立重寫的200個網絡；末兩項為20個


def table_benchmark():
    """表18。"""
    B = results("穩固性結果")["基準"]
    name = {"未外出": ("未外出（%）", 100, 1), "造訪1處": ("造訪1個場所（%）", 100, 1), "造訪2處以上": ("造訪2個以上場所（%）", 100, 1), "當天固定分身點": ("當天每人固定分身點，含根", 1, 3), "隨機分身點": ("每人隨機分身點", 1, 3),
            "場所總數": ("場所總數", 1, 0), "平均接觸人數": ("接觸人數，平均", 1, 1), "接觸人數中位數": ("接觸人數，中位數", 1, 1), "緊密接觸人數": ("緊密接觸人數，平均", 1, 1), "禁止外出時接觸人數": ("緊急狀態接觸人數，平均", 1, 2), "最大連通群體": ("最大連通群體（%）", 100, 1),
            "群聚係數": ("群聚係數", 1, 3), "平均路徑長度": ("平均路徑長度", 1, 2)}
    part = lambda k: (B[f"{k}的抽樣誤差"]["平均"] / B[k]["標準差"]) ** 2      # 抽樣誤差占變異數的比率
    rows = []
    for k, (s, m, d) in name.items():
        a, b = B[k]["平均"] * m, B[k]["標準差"] * m
        x, y = REWRITE[k]
        assert abs(a - x) < 2 * b, k
        rows.append([s, f"{a:,.{d}f}", f"{b:,.{max(d, 1) if d else 0}f}", f"{x:,.{d}f}", f"{y:,.{max(d, 1) if d else 0}f}"])
    keep("表18", "原程式為verification/穩固性結果.json，由verification/robustness.py產生；獨立重寫為verification/獨立重寫/statistical.json", ("原程式未取整的數值", ("指標", "平均", "標準差"), [(name[k][0].replace("（%）", ""), B[k]["平均"], B[k]["標準差"]) for k in name]),
         ("原程式的標準差中，單由抽樣造成的部分", ("指標", "抽樣造成的標準差", "占變異數的比率"), [(k, B[f"{k}的抽樣誤差"]["平均"], part(k)) for k in ("群聚係數", "平均路徑長度")]))
    return "**表18　重現的基準值與獨立重寫的結果。**\n\n" + grid(["指標", "原程式，平均", "標準差", "獨立重寫，平均", "標準差"], ["l18", "r10", "r7", "r11", "r7"], rows) + \
        "\n\n註：標準差為各個網絡的數值之間的標準差。原程式為400個10,000人的網絡；獨立重寫為第4.4節的第一次重寫，以JavaScript完成，為200個網絡，末兩列為20個。前三列限15歲以上且非機構住民。群聚係數與平均路徑長度由抽樣估計：原程式在每個網絡隨機抽1,000人計算群聚係數，接觸少於2人者計為0；並在最大連通群體中隨機抽1,000對，計算兩人之間的最短距離（人口少於10,000人時，抽樣數按比例減少）；其他各表相同。獨立重寫抽400人與60個起點。" + \
        f"因此，這兩列的標準差含有抽樣誤差，不全是網絡之間的差異：原程式單由抽樣造成的標準差約為{B['群聚係數的抽樣誤差']['平均']:.3f}與{B['平均路徑長度的抽樣誤差']['平均']:.3f}，約占變異數的{pc(part('群聚係數'), 0)}%與{pc(part('平均路徑長度'), 0)}%。"


def table_controls():
    """表20。"""
    R = results("穩固性結果")
    rows = []
    for n, x in R["對照模型"].items():
        rows.append([{"容量相同": "容量相同（50人）", "無廣義固定場所": "無擴充的固定場所"}.get(n, n), f"{x['平均接觸人數'][0]:.1f}", f"{x['接觸人數中位數'][0]:.1f}", f"{x['緊密接觸人數'][0]:.1f}", pc(x["前20%的接觸占比"][0]), pc(x["最大連通群體"][0]), f"{x['群聚係數'][0]:.2f}"])
    z = {k: v["重接後"][0] for k, v in R["隨機重接"].items()}
    rows.append(["隨機重接", f"{z['平均接觸人數']:.1f}", f"{z['接觸人數中位數']:.1f}", "—", "—", pc(z["最大連通群體"]), f"{z['群聚係數']:.2f}"])
    keys = ("平均接觸人數", "接觸人數中位數", "緊密接觸人數", "前20%的接觸占比", "最大連通群體", "群聚係數")
    keep("表20", "verification/穩固性結果.json，由verification/robustness.py產生", ("未取整的數值", ("模型", *(f"{k}{s}" for k in keys for s in ("，平均", "，標準誤"))), [(r[0], *(y for k in keys for y in x[k])) for r, x in zip(rows, R["對照模型"].values())] + [("隨機重接", *(y for k in keys for y in R["隨機重接"].get(k, {"重接後": (None, None)})["重接後"]))]))
    return "**表20　對照模型的主要結果。**\n\n" + grid(["模型", "平均接觸人數", "中位數", "緊密接觸", "最高20%占比（%）", "最大連通（%）", "群聚係數"], ["l14", "r8", "r6", "r7", "r10", "r8", "r7"], rows) + \
        "\n\n註：各為24個10,000人網絡的平均，種子相同。隨機重接打散了固定與隨機的區別，因此沒有緊密接觸；其集中程度見圖22b。"


def table_streams():
    """表22。"""
    rows = [["1", "1a年齡、1b機構居住", "各N個"], ["2", "4a就學、4b學制、4c住宿、4d補習", "各N個"], ["3", "2家庭人數", "依抽取次序"], ["4", "3a單人戶、3b多人戶的成年人、3c其餘席位", "各N個"], ["5", "5a就業、5b幼兒與長者的去處", "各N個"],
            ["6", "6a班級、6b負責人、6c其他單元", "各N個"], ["7", "9a容量、9b型別", "各$`\\lceil\\nu N\\rceil`$個"], ["8", "15候選人的次序", "N個"], ["9", "7業務員", "N個"], ["10", "8固定分身點數", "N個"], ["11", "10部門規模", "依抽取次序"], ["12", "16商店的次序、17部門的次序", "$`\\lceil\\nu N\\rceil`$個、每部門1個"],
            ["13", "11職位", "依抽取次序"], ["14", "14外出", "N個"], ["15", "12造訪場所數", "N個，未外出者也占用"], ["16", "13a造訪的次序、13b選擇場所", "各為全部造訪次數"]]
    return "**表22　各步驟使用的亂數流。**\n\n" + grid(["步驟", "亂數流與用途", "個數"], ["l5", "l24", "l14"], rows)


def table_department():
    """表19：部門規模上限的影響。"""
    R = results("穩固性結果")["部門規模上限"]
    rows = [[f"10至{k}人" + ("（預設）" if k == "29" else ""), f"{x['緊密接觸人數'][0]:.1f}", f"{x['接觸人數中位數'][0]:.1f}", f"{x['平均接觸人數'][0]:.0f}", pc(x["最大連通群體"][0]), pc(x["前20%的接觸占比"][0])] for k, x in R.items()]
    keys = ("緊密接觸人數", "接觸人數中位數", "平均接觸人數", "最大連通群體", "前20%的接觸占比")
    keep("表19", "verification/穩固性結果.json，由verification/robustness.py產生", ("未取整的數值", ("規模上限", *(f"{k}{s}" for k in keys for s in ("，平均", "，標準誤"))), [(int(m), *(y for k in keys for y in x[k])) for m, x in R.items()]))
    return "**表19　官方「30人以上」職場拆為部門時，規模上限的影響。**\n\n" + grid(["最大一級的部門規模", "緊密接觸", "中位數", "平均接觸人數", "最大連通（%）", "最高20%占比（%）"], ["l14", "r8", "r8", "r9", "r9", "r11"], rows) + \
        "\n\n註：各為24個10,000人網絡的平均，種子相同。該級距占官方就業者的59.5%。"


def table_params():
    """表23與表24：直接取自README的表3，確保與程式一致；分為兩張表，各在一頁之內。"""
    import sync_spec
    text = (ROOT / "README.md").read_text("utf-8")
    part = text.split("### 3.3 參數表", 1)[1].split("### 3.4", 1)[0]
    rows, raw = [], []
    for s, name, v, d in re.findall(r"^\| ([^|\n]+?) \| `(\w+)` \| `([^`]+)` \| ([^|\n]+?) \|$", part, re.M):
        d = re.sub(r"[，；]見第[\d.]+節", "", d)
        d = re.sub(r"，見第[\d.]+節|見第[\d.]+節", "", d).replace("Ministry of Health and Welfare [MOHW]", "MOHW").replace("Ministry of Justice [MOJ]", "MOJ")
        d = d.replace("；假設，與調查相符", "；假設，事先設定").replace("（$`x_i`$）", "").replace("之cut-off", "之最大值").replace("等於模板長度", "即表4所列固定去處的種類數加1")
        d = re.sub(r"（(G|D|V)-\d\d）", "", d).replace("依需求R-07；", "").replace("依表2", "依表4")
        rows.append([s, v.replace("], [", "]; ["), d])
        raw.append((name, v, d.replace("$`", "$").replace("`$", "$")))
    assert len(rows) == 47 and sync_spec
    cut = [r[0] for r in raw].index("out_child") + 1       # 人口、居住、就業與外出；其後為固定去處、資源、造訪與場所
    head = ["符號", "預設值", "說明與來源"], ["l6", "l24", "l26"]
    for name, part in (("表23", raw[:cut]), ("表24", raw[cut:])):
        keep(name, "README.md的表3，與程式sminet/core/params.py相同", ("程式中的參數", ("程式名稱", "預設值", "說明與來源"), [(n, v, plain(d)) for n, v, d in part]))
    return "**表23　人口、居住、就業與外出的參數。**\n\n" + grid(*head, rows[:cut]) + "\n\n註：有14個數值者依表7的年齡組排列；13個者依表4的角色次序；7個者依宿舍、長照、矯正、補習、托嬰、保母、日照；5個者依幼兒園、國小、國中、高中職、大專。\n\n" + \
        "**表24　固定去處、資源、造訪與場所的參數。**\n\n" + grid(*head, rows[cut:]) + "\n\n註：有13個數值者依表4的角色次序排列；11個者依表9的型別；3個者依時間、體力、金錢。時間預算恆為1天，不列為參數。"

def table_structure():
    """表12：接觸關係與場所關係的結構指標，取400個基準網絡。"""
    S, B = structures(), results("穩固性結果")["基準"]
    stat = lambda k, q: (float(np.mean([x[k][q] for x in S])), float(np.std([x[k][q] for x in S], ddof=1)))
    for q, key in (("平均", "平均接觸人數"), ("最大連通群體", "最大連通群體"), ("群聚係數", "群聚係數"), ("平均路徑長度", "平均路徑長度")):
        assert all(abs(a - b) < 1e-4 for a, b in zip(stat("P", q), (B[key]["平均"], B[key]["標準差"]))), key      # 與表18使用同一批網絡，共有的指標必須相同
    assert abs(stat("E", "節點數")[0] - B["場所總數"]["平均"]) < 1e-4
    name = (("節點數", "節點數", 1, 0), ("關係數", "關係數", 1, 0), ("緊密接觸或固定往來所占比率（%）", "藍", 100, 1), ("每個節點的關係數，平均", "平均", 1, 1), ("關係數的變異係數", "變異係數", 1, 2),
            (r"$`\langle d^2\rangle/\langle d\rangle`$", "異質性", 1, 0), ("最大連通群體（%）", "最大連通群體", 100, 1), ("群聚係數", "群聚係數", 1, 3), ("平均路徑長度", "平均路徑長度", 1, 2),
            ("同配係數", "同配", 1, 3), ("最大核數", "最大核數", 1, 1))
    rows = [[s, *(f"{m * v:,.{dp}f}".replace("-", "−") for k in "PE" for v in stat(k, q))] for s, q, m, dp in name]
    keep("表12", f"{len(S)}個10,000人的網絡，種子為0至{len(S) - 1}，與verification/robustness.py的基準網絡相同", ("未取整的數值", ("指標", "接觸關係，平均", "接觸關係，標準差", "場所關係，平均", "場所關係，標準差"),
         [(s.replace("（%）", "").replace(r"$`\langle d^2\rangle/\langle d\rangle`$", "關係數平方的平均除以關係數的平均"), *stat("P", q), *stat("E", q)) for s, q, _, _ in name]))
    return "**表12　接觸關係與場所關係的結構指標。**\n\n" + grid(["指標", "接觸關係，平均", "標準差", "場所關係，平均", "標準差"], ["l18", "r10", "r7", "r10", "r7"], rows) + \
        "\n\n註：取表18的400個基準網絡，各10,000人；標準差為各個網絡的數值之間的標準差。關係數在接觸關係中為接觸人數，在場所關係中為相鄰場所數；$`\\langle d^2\\rangle/\\langle d\\rangle`$為關係數平方的平均除以關係數的平均。" \
        "群聚係數與平均路徑長度由抽樣估計，方法與表18相同。接觸關係一欄的平均關係數、最大連通群體、群聚係數與平均路徑長度，即表18的數值。"


def table_closure():
    """表13：關閉各類場所之後的最大連通群體與平均接觸人數，取400個基準網絡。"""
    S = structures()
    X = np.array([x["關閉"] for x in S])
    m, sd = X.mean(0), X.std(0, ddof=1)
    case = ("不關閉", *(f"關閉全部{c}" for c in CATEGORY_ZH[1:]), "三類全部關閉")
    dp = lambda v, least: 1 if v >= least else 2
    rows = [[s, f"{a[0]:,.0f}", f"{100 * a[1]:.{dp(100 * a[1], 1)}f}", f"{100 * b[1]:.{dp(100 * a[1], 1)}f}", f"{a[2]:.{dp(a[2], 10)}f}", f"{b[2]:.{dp(a[2], 10)}f}"] for s, a, b in zip(case, m, sd)]
    keep("表13", f"{len(S)}個10,000人的網絡，種子為0至{len(S) - 1}，與verification/robustness.py的基準網絡相同", ("未取整的數值", ("情境", "關閉的場所數，平均", "最大連通群體占人口的比率，平均", "標準差", "平均接觸人數，平均", "標準差"),
         [(s, a[0], a[1], b[1], a[2], b[2]) for s, a, b in zip(case, m, sd)]))
    print("表13：", [(s, round(float(a[0]), 1), round(100 * float(a[1]), 2), round(float(a[2]), 2)) for s, a in zip(case, m)])
    return "**表13　關閉各類場所之後的最大連通群體與平均接觸人數。**\n\n" + grid(["情境", "關閉的場所數", "最大連通群體（%）", "標準差", "平均接觸人數", "標準差"], ["l12", "r8", "r10", "r6", "r9", "r6"], rows) + \
        "\n\n註：取表18的400個基準網絡，各10,000人；標準差為各個網絡的數值之間的標準差。關閉一個場所，是移除它的非根分身點，同住者仍留在該處。營業家庭依營業別歸入職場類或開放場所；一般家庭、宿舍寢室、長照寢室與矯正舍房不關閉。"

CANCELS = {      # 表14：各項政策取消哪些分身點，以論文的用語說明；次序與程式的POLICIES相同
    "school": "學校類場所（班級與補習班）的全部非根分身點，含教師的固定分身點", "work": "職場類場所（公司部門、托嬰中心與日照中心等）的全部非根分身點",
    "leisure": "餐酒館、社團、博物館、運動場館、溜冰館與電影院的全部非根分身點", "dine": "餐廳的隨機分身點；員工的固定分身點保留",
    "cap": "各開放場所超出上限的隨機分身點，由訪客中隨機選出", "load": "各開放場所超出容量一定比率的隨機分身點，由訪客中隨機選出", "open": "開放場所的全部非根分身點",
    "telework": "在公司部門有固定分身點的人之中，隨機選出者在公司部門的固定分身點", "shift": "班級與公司部門的固定分身點，各以相同的機率取消", "less": "全部的隨機分身點，各以相同的機率取消",
    "elder": "65歲以上者的全部非根分身點", "isolate": "隨機選出的個案的全部非根分身點", "quarantine": "隨機選出的個案及其同住者的全部非根分身點", "lockdown": "所有人的全部非根分身點，每個人只留在住處"}


def table_policies():
    """表14：14項政策的作法與參數；名稱、層級與參數取自程式的POLICIES。"""
    assert list(CANCELS) == [q.key for q in POLICIES] and sum(q.key in DEFAULT for q in POLICIES) == 7
    rows = [[j, f"{q.group}層級", q.name + ("＊" if q.key in DEFAULT else ""), CANCELS[q.key], f"{q.label.replace('比例', '比率')}：{q.title(q.default)[len(q.name) + 1:-1]}"] for j, q in enumerate(POLICIES, 1)]
    return "**表14　政策情境的14項政策。**\n\n" + grid(["編號", "層級", "政策", "取消的分身點", "參數"], ["r3", "l6", "l11", "l30", "l14"], rows) + \
        "\n\n註：標示＊者為程式預設勾選的七項，表15的最後一列是它們同時實施的結果。關閉場所是取消它的非根分身點，同住者仍留在該處；營業家庭依營業別歸類，與表13相同。" \
        "人數上限與降載只取消訪客的隨機分身點；訪客全部取消後仍超過上限的場所維持原狀。參數是示例，可以在程式中調整。"


def table_policy():
    """表15：各情境的接觸結構，取400個基準網絡。"""
    V, B, at = scenarios(), results("穩固性結果")["基準"], {q.key: j for j, q in enumerate(POLICIES, 1)}
    stat = lambda k, j: (math.nan, math.nan) if k == "效率" and not j else (float(np.nanmean(V[k][:, j])), float(np.nanstd(V[k][:, j], ddof=1)))      # 不採取措施沒有效率可言
    same = lambda j, k, key: all(abs(u - v) < 1e-4 for u, v in zip(stat(k, j), (B[key]["平均"], B[key]["標準差"])))
    for k, key in (("平均接觸度", "平均接觸人數"), ("接觸度的中位數", "接觸人數中位數"), ("緊密接觸度的平均", "緊密接觸人數"), ("最大連通分量占人口的比例", "最大連通群體")):
        assert same(0, k, key), key                       # 與表18使用同一批網絡，不採取措施時必須相同
    assert same(at["lockdown"], "平均接觸度", "禁止外出時接觸人數")      # 緊急狀態即表18的禁止外出
    C = np.array([x["關閉"] for x in structures()]).mean(0)      # 表13：各列為不關閉、學校類、職場類、開放場所與三類全部；各欄為關閉的場所數、最大連通群體與平均接觸人數
    for key, r in (("school", 1), ("work", 2), ("open", 3)):
        assert abs(stat("最大連通分量占人口的比例", at[key])[0] - C[r, 1]) < 1e-9 and abs(stat("平均接觸度", at[key])[0] - C[r, 2]) < 1e-9, key
    names = scenario_names("＊")
    dp = lambda v, least, lo=1: lo if v >= least else lo + 1
    cell = lambda k, j, scale=1, least=0, lo=1: f"{scale * stat(k, j)[0]:,.{dp(scale * stat(k, j)[0], least, lo)}f}"
    rows = [[s, cell("取消的人次", j, lo=0), cell("減幅", j, 100), cell("緊密接觸度的平均", j, lo=2), cell("度的異質性 ⟨d²⟩/⟨d⟩", j, 1, 10, 0), cell("最大連通分量占人口的比例", j, 100, 1),
             cell("效率", j) if j else "—"] for j, s in enumerate(names)]      # 平均接觸人數與減幅所含的訊息相同，只列減幅，以免表格過寬
    head = ("受影響的人數", "取消的分身點", "取消的分身點占非根分身點的比率", "接觸關係的減幅", "平均接觸人數", "接觸人數中位數", "緊密接觸人數", "關係數平方的平均除以關係數的平均", "最大連通群體占人口的比率",
            "未滿15歲者的平均接觸人數", "15至64歲者的平均接觸人數", "65歲以上者的平均接觸人數", "每取消一個分身點所減少的接觸關係")
    keys = (*(k for k in FIELDS if k != "接觸對數"), "效率")
    keys = (keys[0], keys[1], keys[2], "減幅", *keys[3:])
    assert len(keys) == len(head)
    keep("表15", f"{len(V['減幅'])}個10,000人的網絡，種子為0至{len(V['減幅']) - 1}，與verification/robustness.py的基準網絡相同；政策由sminet/charts/policy.py計算，有隨機成分者在每個網絡各抽一次",
         ("未取整的數值，各網絡的平均", ("情境", *head), [(s, *(None if k == "效率" and not j else stat(k, j)[0] for k in keys)) for j, s in enumerate(names)]),
         ("各網絡之間的標準差", ("情境", *head), [(s, *(None if k == "效率" and not j else stat(k, j)[1] for k in keys)) for j, s in enumerate(names)]))
    print("表15：", [(s, *(round(stat(k, j)[0], 4) for k in ("取消的人次", "取消的人次占非根分身點的比例", "減幅", "平均接觸度", "接觸度的中位數", "緊密接觸度的平均", "最大連通分量占人口的比例", "效率"))) for j, s in enumerate(names)])
    print("表15：減幅的標準差（百分點）", {s: round(100 * stat("減幅", j)[1], 1) for j, s in enumerate(names)}, "受影響的人數", {s: round(stat("受影響的人數", j)[0]) for j, s in enumerate(names)})
    print("表15：三個年齡層的平均接觸人數", {s: [round(stat(k, j)[0], 1) for k in FIELDS[-3:]] for j, s in enumerate(names)})
    return "**表15　各項政策實施後的接觸結構。**\n\n" + grid(["情境", "取消的分身點", "減幅（%）", "緊密接觸人數", r"$`\langle d^2\rangle/\langle d\rangle`$", "最大連通群體（%）", "效率"],
                                                   ["l18", "r9", "r8", "r9", "r7", "r11", "r6"], rows) + \
        "\n\n註：取表18的400個基準網絡，各10,000人，數值為各網絡的平均；平均接觸人數、各年齡層的數值與各網絡之間的標準差，見圖18與隨附的圖表數據。編號、作法與參數見表14；最後一列為表14標示＊的七項同時實施。" \
        "減幅為接觸關係的條數相對於不採取措施時減少的比率；$`\\langle d^2\\rangle/\\langle d\\rangle`$的定義見表12；效率為每取消一個分身點所減少的接觸關係條數。" \
        "有隨機成分的政策在每個網絡各抽一次。學校停課、職場關閉與開放場所全部關閉，即表13的三種情境。"


TABLES = {"角色": table_roles, "年齡": table_ages, "單元": table_units, "開放場所": table_venues, "資源": table_limits, "內部驗證": table_internal, "結構": table_structure, "關閉": table_closure, "政策": table_policies, "政策結果": table_policy, "外部對照": table_survey, "基準": table_benchmark, "對照模型": table_controls, "部門": table_department, "亂數流": table_streams, "參數": table_params}

NEW = {     # README以外的文獻；期刊論文的書目資料已由Crossref核對，新聞稿已由原網頁核對
    "Aleta": "Aleta, A., Martín-Corral, D., Pastore y Piontti, A., Ajelli, M., Litvinova, M., Chinazzi, M., Dean, N. E., Halloran, M. E., Longini, I. M., Jr., Merler, S., Pentland, A., Vespignani, A., Moro, E., & Moreno, Y. (2020). Modelling the impact of testing, contact tracing and household quarantine on second waves of COVID-19. *Nature Human Behaviour, 4*(9), 964–971. https://doi.org/10.1038/s41562-020-0931-9",
    "Cauchemez": "Cauchemez, S., Ferguson, N. M., Wachtel, C., Tegnell, A., Saour, G., Duncan, B., & Nicoll, A. (2009). Closure of schools during an influenza pandemic. *The Lancet Infectious Diseases, 9*(8), 473–481. https://doi.org/10.1016/S1473-3099(09)70176-8",
    "Chang": "Chang, S., Pierson, E., Koh, P. W., Gerardin, J., Redbird, B., Grusky, D., & Leskovec, J. (2021). Mobility network models of COVID-19 explain inequities and inform reopening. *Nature, 589*(7840), 82–87. https://doi.org/10.1038/s41586-020-2923-3",
    "Ferguson": "Ferguson, N. M., Cummings, D. A. T., Fraser, C., Cajka, J. C., Cooley, P. C., & Burke, D. S. (2006). Strategies for mitigating an influenza pandemic. *Nature, 442*(7101), 448–452. https://doi.org/10.1038/nature04795",
    "Halloran": "Halloran, M. E., Ferguson, N. M., Eubank, S., Longini, I. M., Jr., Cummings, D. A. T., Lewis, B., Xu, S., Fraser, C., Vullikanti, A., Germann, T. C., Wagener, D., Beckman, R., Kadau, K., Barrett, C., Macken, C. A., Burke, D. S., & Cooley, P. (2008). Modeling targeted layered containment of an influenza pandemic in the United States. *Proceedings of the National Academy of Sciences, 105*(12), 4639–4644. https://doi.org/10.1073/pnas.0706849105",
    "MOHW2021": "Ministry of Health and Welfare. (2021, May 15). *因應社區傳播有擴大趨勢，指揮中心自即日起至5月28日提升雙北地區疫情警戒至第三級，加嚴、加大全國相關限制措施，嚴守社區防線* [Press release]. Taiwan. https://mohw.gov.tw/cp-5016-60685-1.html",
    "Albert": "Albert, R., Jeong, H., & Barabási, A.-L. (2000). Error and attack tolerance of complex networks. *Nature, 406*(6794), 378–382. https://doi.org/10.1038/35019019",
    "Borgatti": "Borgatti, S. P., & Everett, M. G. (1997). Network analysis of 2-mode data. *Social Networks, 19*(3), 243–269. https://doi.org/10.1016/S0378-8733(96)00301-2",
    "Grimm": "Grimm, V., Railsback, S. F., Vincenot, C. E., Berger, U., Gallagher, C., DeAngelis, D. L., Edmonds, B., Ge, J., Giske, J., Groeneveld, J., Johnston, A. S. A., Milles, A., Nabe-Nielsen, J., Polhill, J. G., Radchuk, V., Rohwäder, M.-S., Stillman, R. A., Thiele, J. C., & Ayllón, D. (2020). The ODD protocol for describing agent-based and other simulation models: A second update to improve clarity, replication, and structural realism. *Journal of Artificial Societies and Social Simulation, 23*(2), Article 7. https://doi.org/10.18564/jasss.4259",
    "Kitsak": "Kitsak, M., Gallos, L. K., Havlin, S., Liljeros, F., Muchnik, L., Stanley, H. E., & Makse, H. A. (2010). Identification of influential spreaders in complex networks. *Nature Physics, 6*(11), 888–893. https://doi.org/10.1038/nphys1746",
    "Latapy": "Latapy, M., Magnien, C., & Del Vecchio, N. (2008). Basic notions for the analysis of large two-mode networks. *Social Networks, 30*(1), 31–48. https://doi.org/10.1016/j.socnet.2007.04.006",
    "Marino": "Marino, S., Hogue, I. B., Ray, C. J., & Kirschner, D. E. (2008). A methodology for performing global uncertainty and sensitivity analysis in systems biology. *Journal of Theoretical Biology, 254*(1), 178–196. https://doi.org/10.1016/j.jtbi.2008.04.011",
    "Maslov": "Maslov, S., & Sneppen, K. (2002). Specificity and stability in topology of protein networks. *Science, 296*(5569), 910–913. https://doi.org/10.1126/science.1065103",
    "Mossong": "Mossong, J., Hens, N., Jit, M., Beutels, P., Auranen, K., Mikolajczyk, R., Massari, M., Salmaso, S., Scalia Tomba, G., Wallinga, J., Heijne, J., Sadkowska-Todys, M., Rosinska, M., & Edmunds, W. J. (2008). Social contacts and mixing patterns relevant to the spread of infectious diseases. *PLoS Medicine, 5*(3), Article e74. https://doi.org/10.1371/journal.pmed.0050074",
    "Newman2002": "Newman, M. E. J. (2002). Assortative mixing in networks. *Physical Review Letters, 89*(20), Article 208701. https://doi.org/10.1103/PhysRevLett.89.208701",
    "Pastor-Satorras": "Pastor-Satorras, R., & Vespignani, A. (2001). Epidemic spreading in scale-free networks. *Physical Review Letters, 86*(14), 3200–3203. https://doi.org/10.1103/PhysRevLett.86.3200",
    "Seidman": "Seidman, S. B. (1983). Network structure and minimum degree. *Social Networks, 5*(3), 269–287. https://doi.org/10.1016/0378-8733(83)90028-X",
    "ten Broeke": "ten Broeke, G., van Voorn, G., & Ligtenberg, A. (2016). Which sensitivity analysis method should I use for my agent-based model? *Journal of Artificial Societies and Social Simulation, 19*(1), Article 5. https://doi.org/10.18564/jasss.2857"}
D_ = "Directorate-General of Budget, Accounting and Statistics. "
CITED = ["Banerjee", "Barabási, A.-L., & Albert", "Breiger", "Centers for Disease Control", "Clauset", *(D_ + k for k in ("(2012)", "(2021)", "(2026)", "(n.d.-a)", "(n.d.-b)", "(n.d.-c)", "(n.d.-d)", "(n.d.-e)")), "Eubank", "Fu, Y.-C.", "Control Yuan. (n.d.)", "Control Yuan. (2018", "Ministry of Culture. (2026)", "老人福利機構設立標準", "兒童及少年福利機構設置標準", "兒童課後照顧服務班與中心設立及管理辦法", "長期照顧服務機構設立標準",
         "Guillaume", "Huang, C.-Y., Sun, C.-T., Hsieh, J.-L., & Lin", "Huang, C.-Y., Sun, C.-T., Hsieh, J.-L., Chen", "Kraay", *("Ministry of Education. " + k for k in ("(2025a)", "(2025b)", "(2026)")), *("Ministry of Health and Welfare. " + k for k in ("(2016)", "(2019)", "(2025a", "(2025b)", "(2026)")),
         "Ministry of Justice. (2025)", "Ministry of Justice. (2026)", "Ministry of Labor. (2026)", "Ministry of the Interior. (2026", "Ministry of Transportation and Communications. (2021)", "Ministry of Transportation and Communications. (2023)", "Newman, M. E. J., Strogatz", "Schneider", "Shahzamal", "van Doremalen", "Watts"]


def references():
    """依APA第7版排序的參考文獻；README已有者直接取用。"""
    src = [x for x in (ROOT / "README.md").read_text("utf-8").split("\n## References", 1)[1].split("\n") if x.strip()]
    out = list(NEW.values())
    for k in CITED:
        m = [x for x in src if x.startswith(k)]
        assert len(m) == 1, (k, len(m))
        out += m
    return "\n\n".join(sorted(out, key=lambda x: x.lower().replace("á", "a").replace("(n.d.", "(0").replace("& ", "")))      # APA：無日期者排在有日期者之前；作者之間的&不參與排序


def fill():
    """把表格與參考文獻填入論文；重複執行結果相同。"""
    f = PAPER / "模型與方法.md"
    t = f.read_text("utf-8")
    for k, make in TABLES.items():
        t, n = re.subn(rf"<!--表:{k}-->\n.*?<!--/表-->", lambda _: f"<!--表:{k}-->\n{make()}\n<!--/表-->", t, flags=re.S)
        assert n == 1, k
    t = t.split("\n## References", 1)[0] + "\n## References\n\n" + references() + "\n"
    f.write_text(t, "utf-8")
    return t


HEAD = r"""\usepackage{url}
\linespread{1.3}
\XeTeXlinebreaklocale "zh"
\XeTeXlinebreakskip = 0pt plus 1pt
\usepackage{etoolbox}
\AtBeginEnvironment{verbatim}{\footnotesize\linespread{1.15}\selectfont}
\setlength{\emergencystretch}{3em}
\newcommand{\capfont}{\sffamily\linespread{1}\fontsize{8.6}{11.6}\selectfont\setlength{\parskip}{0pt}\setlength{\parindent}{0pt}}
\newenvironment{captitle}{\par\begingroup\capfont\bfseries\centering}{\par\endgroup}
% 說明文字左右對齊，末行置中；只有一行時即為置中
\newenvironment{captext}[1]{\par\begingroup\capfont\leftskip=#1 plus 1fil\rightskip=#1 plus -1fil\parfillskip=0pt plus 2fil\relax}{\par\endgroup}
\usepackage{float}
% 每頁至多一個圖表在頁首、一個在頁尾；整頁都是圖表時，第一個頂天，最後一個立地
\setcounter{topnumber}{1}\setcounter{bottomnumber}{1}\setcounter{totalnumber}{2}
\renewcommand{\topfraction}{0.9}\renewcommand{\bottomfraction}{0.75}\renewcommand{\textfraction}{0.08}\renewcommand{\floatpagefraction}{0.8}
\setlength{\textfloatsep}{24pt plus 4pt minus 4pt}\setlength{\floatsep}{22pt plus 4pt minus 4pt}
\makeatletter\setlength{\@fptop}{0pt}\setlength{\@fpsep}{22pt plus 1fil}\setlength{\@fpbot}{0pt}\makeatother
"""


def pdf(t, font="Songti TC", caption="Heiti TC"):
    """輸出PDF：正文用明體，圖表的標題、說明與註用較小的黑體；圖表為浮動區塊，只排在頁首或頁尾，不跨頁。"""
    title, body = re.match(r"# (.+?)\n(.*)", convert(t), re.S).groups()
    raw = lambda s: f"\n```{{=latex}}\n{s}\n```\n\n"
    env = lambda name, text, arg="": raw(rf"\begin{{{name}}}{arg}") + text + "\n" + raw(rf"\end{{{name}}}") if text else ""

    def figure(m):
        size = "{width=86%}" if re.search("overview|flow|network", m[1]) else ""      # 較高的圖略縮，可以與另一個圖表排在同一頁
        return raw(r"\begin{figure}[tbp]\centering") + f"{m[1]}{size}\n" + raw(r"\vspace{5pt}") + env("captitle", m[2]) + raw(r"\vspace{2pt}") + env("captext", m[3], "{0.8cm}") + raw(r"\end{figure}")

    def table(m):
        gap = {True: r"\setlength{\extrarowheight}{4.5pt}", False: ""}[m[1].startswith(SPACED)]      # 列距加大的表格
        return raw(rf"\begin{{table}}[tbp]\centering\footnotesize\linespread{{1.1}}\selectfont{gap}") + env("captitle", m[1]) + raw(r"\vspace{3pt}") + m[2] + "\n" + raw(r"\vspace{2pt}") + env("captext", m[3], "{0.3cm}") + raw(r"\end{table}")
    widths = column_filter(body)
    body = re.sub(r"(?m)^```\w*\n(?=演算法)(?:.*\n)*?```$", lambda m: raw(rf"\Needspace{{{0.85 * m[0].count(chr(10)):.1f}\baselineskip}}") + m[0], body)      # 演算法不跨頁
    body = body.replace("若要得到逐一相同的網絡", raw(r"\suppressfloats[t]") + "若要得到逐一相同的網絡", 1).replace("## References", raw(r"\clearpage") + "## References")
    body = TABLE.sub(table, FIGURE.sub(figure, body))
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "p.md").write_text(f'---\ntitle: "{title}"\n---\n{body}', "utf-8")
        (Path(d) / "w.lua").write_text(widths, "utf-8")
        (Path(d) / "h.tex").write_text(HEAD + art.NEEDSPACE, "utf-8")
        subprocess.run(["pandoc", f"{d}/p.md", "-f", "markdown-implicit_figures+autolink_bare_uris", "-s", "-o", f"{d}/p.tex", "--columns=9999", "--lua-filter", f"{d}/w.lua", "--shift-heading-level-by=-1",
                        "-H", f"{d}/h.tex", "-V", f"CJKmainfont={font}", "-V", f"CJKsansfont={caption}", "-V", f"CJKmonofont={caption}", "-V", "geometry:a4paper,margin=2.2cm", "-V", "fontsize=11pt", "-V", "colorlinks=true"], check=True)
        tex = (Path(d) / "p.tex").read_text("utf-8")
        tex = re.sub(r"\\begin\{longtable\}\[\]", r"\\begin{tabular}", tex).replace(r"\end{longtable}", r"\end{tabular}")      # longtable不能放入浮動區塊；此時每張表都在一頁之內
        tex = re.sub(r"(?m)^\\(endhead|endfirsthead|endlastfoot|endfoot)\s*$\n?", "", tex).replace("](圖/", f"]({PAPER}/圖/").replace("{圖/", f"{{{PAPER}/圖/")
        (Path(d) / "p.tex").write_text(tex, "utf-8")
        for _ in range(2):                                # 第二次確定浮動區塊與連結的位置
            r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "p.tex"], cwd=d, capture_output=True, text=True, errors="replace")
            assert r.returncode == 0, r.stdout[-1800:]
        shutil.copy(f"{d}/p.pdf", PAPER / "模型與方法.pdf")
        print("\n".join(x for x in r.stdout.split("\n") if re.search("Float too large|Overfull .vbox", x)))
    print(PAPER / "模型與方法.pdf")


def summary():
    """表21所依據的未取整數值。"""
    R = results("穩固性結果")
    keys = ("最大連通群體", "平均接觸人數", "接觸人數中位數", "緊密接觸人數", "前20%的接觸占比", "業務員占超級節點", "業務員占人口", "群聚係數")
    share = {"平均接觸人數高於中位數": "平均高於中位數的比率", "最高20%的人所占的接觸低於六成": "前20%占比低於六成的比率", "業務員占超級節點的比率高於占人口的比率": "業務員占超級節點高於占人口的比率"}
    keep("表21", "verification/穩固性結果.json，由verification/robustness.py產生；「預設」為400個10,000人的網絡，範圍為1,500組設定", ("各指標", ("指標", "預設，平均", "預設，標準差", "全域，第2.5百分位", "全域，中位數", "全域，第97.5百分位"), [(k, R["基準"][k]["平均"], R["基準"][k]["標準差"], *(R["全域"]["分位數"][k][j] for j in (1, 3, 5))) for k in keys if k in R["全域"]["分位數"]]),
         ("成立的設定所占比率", ("敘述", "比率"), [(k, R["全域"][v]) for k, v in share.items()]),
         ("其他依據", ("項目", "數值"), (("部門規模上限為99人時的緊密接觸人數", R["部門規模上限"]["99"]["緊密接觸人數"][0]), ("業務員的造訪指數為2.5時，業務員占超級節點的比率", R["逐一改變"]["業務員造訪指數α"]["高"]["業務員占超級節點"][0]), ("隨機重接後的群聚係數", R["隨機重接"]["群聚係數"]["重接後"][0]))))


def workbook(t):
    """把論文t的全部圖表數據寫成docs/論文/圖表數據.xlsx；須先執行所有的繪圖與製表函式。"""
    summary()
    md = convert(t)
    export(PAPER / "圖表數據.xlsx", [(re.search(r"圖/(\w+)\.png", m[1])[1], m[2].rstrip("。"), m[3]) for m in FIGURE.finditer(md)], [(m[1].rstrip("。"), m[2], m[3]) for m in TABLE.finditer(md)])


FIGURES = {f.__name__[4:]: f for f in (fig_concept, fig_overview, fig_flow, fig_population, fig_household, fig_roles, fig_units, fig_venues, fig_business, fig_jobs, fig_outing, fig_attachment, fig_network, fig_projection,
                                       fig_contacts, fig_mixing, fig_structure, fig_policy, fig_validation, fig_sensitivity, fig_global, fig_scale, fig_controls)}


def main():
    """依命令列重畫圖並輸出文件。"""
    setup_fonts()
    want = [a for a in sys.argv[1:] if a in FIGURES] or ([] if "文件" in sys.argv[1:] else list(FIGURES))
    for k in want:
        FIGURES[k]()
    if len(want) in (0, len(FIGURES)):
        t = fill()
        if want:
            workbook(t)
        pdf(t)
        print("Word檔請執行：python tools/paper_docx.py（需要python-docx）")


if __name__ == "__main__":
    main()
