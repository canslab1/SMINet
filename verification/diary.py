#!/usr/bin/env python3
"""以臺灣2010年的接觸日誌（Fu et al., 2012）檢驗模型：由潛在接觸推算日誌的紀錄，再與沒有用於校準的項目比較。

執行：python verification/diary.py（約30秒；加上--figure只依現有結果重畫圖）
輸出：verification/日誌比對結果.json、docs/images/日誌比對_年齡型態.png、docs/images/日誌比對_誤差.png
說明：docs/接觸日誌比對報告.md

日誌只記錄有交談或肢體接觸的人，模型則計入當天到過同一場所的所有人，因此須先經過觀測模型：同住者、學校職場與其他三類的潛在接觸，各以固定的機率被記入日誌，合計以40人為上限。
三個機率只由日誌中三類關係的平均人數校準；年齡型態、個人差異，以及學校與職場的比例，都保留為檢驗。
檢驗的標準在計算之前訂定；「事後分析」是看過結果之後才加入的，用來尋找落差的來源，不作為通過與否的依據。
"""
import json, sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import sparse

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT.parent), str(OUT)]
from robustness import CONTROL, build
from sminet.core.generator import generate
from sminet.core.params import CLASS, CRAM, HOME, NURSERY, Params

N, SEEDS, CAP = 10_000, 24, 40
PEOPLE = 1943
TIE = np.array([6249, 8947, 9063]) / PEOPLE                # 日誌表1：家人、學校或職場、其他，每人每天的人數
PLACE = {"學校": 4691 / PEOPLE, "職場": 6033 / PEOPLE, "家中": 7486 / PEOPLE}      # 日誌表1：接觸發生的地點
SD = 9.3
# 日誌圖1的長條長度（男、女），由圖檔的像素量得；年齡組為0至4、5至9、…、80至84、85歲以上
FIGURE = np.array([[9.40, 10.78], [17.98, 17.36], [17.85, 15.71], [16.33, 13.61], [11.21, 15.11], [12.63, 13.19], [13.63, 13.61], [13.97, 12.90], [12.34, 14.11],
                   [12.84, 13.79], [11.37, 10.12], [11.87, 9.75], [8.96, 9.62], [10.50, 7.58], [8.51, 8.13], [6.38, 7.89], [6.75, 7.10], [5.99, 5.35]])
CENSUS = np.array([953052, 1142432, 1487029, 1592996, 1579709, 1871023, 1999023, 1761114, 1816632, 1850891, 1725138, 1523785, 996482, 2444760])      # 2010年普查常住人口，5歲年齡組至65歲以上
OLD = np.array([722238, 639462, 490590, 0.6 * 592470, 0.4 * 592470]) / 2444760      # 65歲以上5個年齡組的占比；普查只有80歲以上的合計，80至84歲暫以其中60%計


def bands(v):
    """把0至4、5至9、10至14歲三組，依人數改分為模型的0至5、6至11、12至14歲。"""
    a, b, c = v
    return a + b / 5, 4 * b / 5 + 2 * c / 5, 3 * c / 5


def diary_ages():
    """日誌的平均接觸人數，合併為模型的14個年齡組。"""
    m = FIGURE.mean(1)
    top, w = bands(CENSUS[:3] * m[:3]), bands(CENSUS[:3])
    return np.r_[[x / y for x, y in zip(top, w)], m[3:13], (m[13:] * OLD).sum()]


def scenario():
    """2010年情境：只更換年齡、戶量、班級人數與幼兒園就讀率四組輸入。"""
    p = Params()
    age = np.r_[bands(CENSUS[:3]), CENSUS[3:]] / 1000
    small = (182049 + 249409) / (1000 * age[0])            # 98學年幼稚園學生與托兒所收托人數，除以0至5歲人口
    return replace(p, age_w=tuple(float(x) for x in age), hh_w=(11.21, 24.29, 21.71, 24.49, 11.49, 4.30, 1.78, 0.42, 0.31),
                   class_size=(182049 / 9602, 1593414 / 59496, 948634 / 28332, (403183 + 354608) / (10112 + 8512), 39.3), stu_p=(small, *p.stu_p[1:]))


INPUTS = ("age_w", "hh_w", "class_size", "stu_p")
then = lambda p, names=INPUTS: replace(p, **{k: getattr(scenario(), k) for k in names})
MODEL = {"2010年情境": scenario(), "原參數": Params(), "2010年情境，無擴充的固定場所": then(CONTROL["無廣義固定場所"])}
LATER = {     # 事後分析：每次只改變一項
    "只更換年齡": then(Params(), ("age_w",)), "只更換戶量": then(Params(), ("hh_w",)), "只更換班級人數": then(Params(), ("class_size",)), "只更換幼兒就學率": then(Params(), ("stu_p",)),
    "無安親補習班": replace(scenario(), cram_p=(0,) * 5), "只保留安親補習班": replace(then(CONTROL["無廣義固定場所"]), cram_p=Params().cram_p),
    "部門上限49人": then(build(dept=49)), "部門上限99人": then(build(dept=99))}


def count(job):
    """一個網絡中每個人的潛在接觸：[年齡組, 同住者, 學校職場, 其他, 其中在學校, 其中在職場, 職場的其他接觸, 家中的其他接觸]。"""
    name, seed = job
    w, _ = generate({**MODEL, **LATER}[name], N, seed)
    X = lambda m: sparse.csr_matrix((np.ones(m.sum(), np.int32), (w.mi[m], w.me[m])), shape=(w.N, w.M))
    near = lambda A, B: _hollow((A @ B.T).tocsr())
    kind = w.s[w.me]
    root, fixed, school = w.ml == 0, w.ml < 3, (w.ml > 0) & np.isin(kind, (CLASS, CRAM, NURSERY))
    work = (w.ml > 0) & fixed & ~school                    # 含家庭商店的員工與機構的照顧人員
    everyone = X(root | ~root)
    home, close, full = near(X(root), X(root)), near(X(fixed), X(fixed)), near(everyone, everyone)
    mate = close - close.multiply(home)
    atschool = near(X(school & fixed), X(school & fixed))
    atwork = near(X(work), everyone)
    other = full - full.multiply(close)
    athome = near(X(kind == HOME), X(kind == HOME))       # 家庭商店、工作室與保母家的訪客；模型沒有其他的住家訪客
    total = lambda m: np.asarray((m > 0).sum(1)).ravel()
    return np.c_[w.g, total(home), total(mate), total(other), total(mate.multiply(atschool)), total(mate.multiply(atwork) - mate.multiply(atwork).multiply(atschool)), total(other.multiply(atwork)), total(other.multiply(athome))]


def _hollow(A):
    """去除對角線並改為0與1。"""
    A = (A > 0).astype(np.int32)
    A = (A - sparse.diags(A.diagonal(), dtype=np.int32)).tocsr()
    A.eliminate_zeros()
    return A


def observe(T, p, rng, off=0.0):
    """由潛在接觸產生日誌：各類以機率p被記入，超過上限者依比例減少；off為沒有學校職場接觸的日子所占的比率。"""
    p = np.minimum(p, 1)
    k = rng.binomial(T[:, 1:4].astype(int), p).astype(float)
    if off:
        k[rng.random(len(k)) < off, 1] = 0
    s = k.sum(1)
    return k * np.minimum(1, CAP / np.maximum(s, 1))[:, None]


def fit(T, one=False, off=0.0):
    """校準機率，使上限之後三類的平均人數與日誌相同；one為不分關係的簡單模型。"""
    p = TIE / T[:, 1:4].mean(0) if not one else np.full(3, TIE.sum() / T[:, 1:4].sum(1).mean())
    for _ in range(25):
        k = observe(T, p, np.random.default_rng(7), off).mean(0)
        p = np.minimum(p * (TIE / k if not one else TIE.sum() / k.sum()), 1)
    return p


def judge(T, p, off=0.0):
    """各項檢驗的預測值。"""
    k = observe(T, p, np.random.default_rng(11), off)
    s = k.sum(1)
    age = np.array([s[T[:, 0] == g].mean() for g in range(14)])
    want = diary_ages()
    q = np.minimum(p, 1)
    school, work = q[1] * T[:, 4].mean(), q[1] * T[:, 5].mean() + q[2] * T[:, 6].mean()
    return dict(機率=q.tolist(), 三類平均=k.mean(0).tolist(), 年齡別=age.tolist(), 年齡誤差=float(np.abs(age / want - 1).mean()), 年齡相關=float(np.corrcoef(age, want)[0, 1]), 標準差=float(s.std()),
                學校比職場=float(school / work), 家中非同住=float(q[2] * T[:, 7].mean()), 達上限=float((s >= CAP - 1e-9).mean()), 年齡別三類=[[float(k[T[:, 0] == g, j].mean()) for j in range(3)] for g in range(14)])


def score(age, want=None):
    """年齡型態的平均絕對百分比誤差；want可為多組模擬的日誌。"""
    return np.abs(np.asarray(age) / (diary_ages() if want is None else want) - 1).mean(-1)


def noise(R, reps=20_000):
    """抽樣誤差：依各年齡組的受訪人數，模擬重做日誌調查時的平均數，看模型之間的差距是否穩定。"""
    want, share = diary_ages(), np.r_[bands(CENSUS[:3]), CENSUS[3:]]
    se = SD / np.sqrt(PEOPLE * share / share.sum())
    D = want + np.random.default_rng(3).normal(size=(reps, 14)) * se
    full = score(R["2010年情境"]["年齡別"], D)
    rival = {k: score(R[k]["年齡別"], D) for k in ("簡單模型：不分關係", "2010年情境，無擴充的固定場所", "無安親補習班")} | {"簡單模型：每人相同": score(np.full(14, TIE.sum()), D)}
    return dict(各組標準誤=se.tolist(), 完全正確時的誤差=float(np.abs(D / want - 1).mean()), 完整模型較準的比率={k: float((full < v).mean()) for k, v in rival.items()},
                差距的95區間={k: np.percentile(v - full, [2.5, 97.5]).tolist() for k, v in rival.items()})


def split(T):
    """事後分析：學校與職場各用一個機率，分別以日誌的發生地點校準；其餘接觸同前。"""
    p = fit(T)
    rng, q = np.random.default_rng(5), np.array([PLACE["學校"] / T[:, 4].mean(), (PLACE["職場"] - p[2] * T[:, 6].mean()) / T[:, 5].mean()])
    k = np.c_[rng.binomial(T[:, 1].astype(int), min(p[0], 1)), rng.binomial(T[:, 4].astype(int), q[0]), rng.binomial(T[:, 5].astype(int), min(q[1], 1)), rng.binomial(T[:, 3].astype(int), p[2])].astype(float)
    s = np.minimum(k.sum(1), CAP)
    age = [float(s[T[:, 0] == g].mean()) for g in range(14)]
    return dict(學校機率=float(q[0]), 職場機率=float(q[1]), 年齡別=age, 年齡誤差=float(score(age)), 標準差=float(s.std()), 平均=float(s.mean()))


def figure():
    """依結果檔繪製報告的兩張圖：各年齡組的平均接觸人數，以及各種設定的年齡型態誤差。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sminet.charts.theme import LIGHT as C, setup_fonts
    from sminet.core.params import BANDS
    setup_fonts()
    R = json.loads((OUT / "日誌比對結果.json").read_text("utf-8"))
    img = OUT.parent / "docs" / "images"
    x, se = np.arange(14), np.array(R["抽樣誤差"]["各組標準誤"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, layout="constrained")
    lines = (("(a) 預訂的檢驗", (("2010年情境", "本模型", C.parts[0], "-"), ("簡單模型：不分關係", "簡單模型：不分關係", C.parts[3], "--"))),
             ("(b) 事後分析：兩種能減少誤差的改變", (("2010年情境", "本模型", C.parts[0], "-"), ("無安親補習班", "移除安親補習班", C.parts[1], "--"), ("學校與職場各用一個機率", "學校與職場各用一個機率", C.parts[2], ":"))))
    for ax, (title, rows) in zip(axes, lines):
        ax.errorbar(x, R["日誌"]["年齡別"], 1.96 * se, fmt="o", ms=6, color=C.ink, ecolor=C.axis, elinewidth=1.6, label="接觸日誌（95%區間）", zorder=4)
        for key, name, col, style in rows:
            ax.plot(x, R[key]["年齡別"], style, color=col, lw=2, label=name, zorder=3)
        ax.set_title(title, loc="left", fontsize=11, color=C.ink)
        ax.set_xticks(x, [b.replace("-", "–") for b in BANDS], rotation=45, fontsize=8.8, color=C.ink2)
        ax.set_xlabel("年齡組（歲）", fontsize=9.3, color=C.ink2)
        ax.grid(axis="y", color=C.grid, lw=0.8)
        ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=C.ink)
    axes[0].set_ylabel("平均接觸人數（人／日）", fontsize=9.3, color=C.ink2)
    axes[0].set_ylim(0, 27)
    _finish(fig, axes, img / "日誌比對_年齡型態.png", C)
    rows = [("本模型（2010年情境）", "2010年情境", 0), ("本模型（原參數）", "原參數", 0), ("簡單模型：不分關係", "簡單模型：不分關係", 3), ("簡單模型：每人相同", "簡單模型：每人相同", 3),
            ("移除全部擴充的固定場所", "2010年情境，無擴充的固定場所", None), ("只移除安親補習班", "無安親補習班", None), ("學校與職場各用一個機率", "學校與職場各用一個機率", None), ("部門上限由29人改為49人", "部門上限49人", None), ("部門上限由29人改為99人", "部門上限99人", None)]
    fig, ax = plt.subplots(figsize=(8.6, 3.9), layout="constrained")
    for i, (name, key, c) in enumerate(rows):
        v = 100 * R[key]["年齡誤差"]
        ax.barh(-i - 0.5 * (i > 3), v, 0.62, color=C.place if c is None else C.parts[c])
        ax.text(v + 0.25, -i - 0.5 * (i > 3), f"{v:.1f}", va="center", fontsize=9, color=C.ink)
    ax.set_yticks([-i - 0.5 * (i > 3) for i in range(len(rows))], [x[0] for x in rows], fontsize=9.3, color=C.ink)
    low = 100 * R["抽樣誤差"]["完全正確時的誤差"]
    for v, s in ((low, f"抽樣誤差本身\n約{low:.1f}"), (20, "預訂的標準\n20")):
        ax.plot((v, v), (-9.1, 0.5), color=C.ink2, lw=1.1, ls=(0, (4, 3)))
        ax.text(v, 0.65, s, ha="center", va="bottom", fontsize=8.8, color=C.ink2, linespacing=1.3)
    ax.set_xlim(0, 22)
    ax.set_ylim(-9.1, 0.6)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("14個年齡組的平均絕對百分比誤差（%）", fontsize=9.3, color=C.ink2)
    _finish(fig, [ax], img / "日誌比對_誤差.png", C)


def _finish(fig, axes, path, C):
    """去除多餘的框線並存檔。"""
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(C.axis)
        ax.tick_params(length=0, labelcolor=C.ink2)
    fig.savefig(path, dpi=180, facecolor="white")


def main():
    """計算預訂的檢驗與事後分析，並存檔。"""
    names = [*MODEL, *LATER]
    with Pool() as pool:
        D = pool.map(count, [(n, s) for n in names for s in range(SEEDS)], chunksize=1)
    want = diary_ages()
    R = {"日誌": dict(三類平均=TIE.tolist(), 年齡別=want.tolist(), 標準差=SD, 學校比職場=PLACE["學校"] / PLACE["職場"], 家中非同住至少=PLACE["家中"] - TIE[0])}
    for j, n in enumerate(names):
        part = D[j * SEEDS:(j + 1) * SEEDS]
        T = np.concatenate(part)
        p = fit(T)
        R[n] = dict(潛在接觸=T[:, 1:4].mean(0).tolist(), 潛在地點=T[:, 4:].mean(0).tolist(), 年齡別潛在=[[float(T[T[:, 0] == g, c].mean()) for c in (1, 2, 3)] for g in range(14)], 需要的機率=(TIE / T[:, 1:4].mean(0)).tolist(), **judge(T, p))
        if j == 0:
            each = [judge(x, p) for x in part]
            R[n]["網絡間標準差"] = {k: float(np.std([e[k] for e in each], ddof=1)) for k in ("年齡誤差", "標準差", "學校比職場")}
            R["簡單模型：不分關係"] = judge(T, fit(T, True))
            R["週末沒有學校職場接觸"] = judge(T, fit(T, off=2 / 7), 2 / 7)
            R["學校與職場各用一個機率"] = split(T)
    R["簡單模型：每人相同"] = dict(年齡誤差=float(score(np.full(14, TIE.sum()))), 標準差=0.0)
    hh = np.array(scenario().hh_w)
    size = np.arange(1, 10)
    R["2010年官方戶量的平均同住人數"] = float((size * (size - 1) * hh).sum() / (size * hh).sum())
    R["抽樣誤差"] = noise(R)
    (OUT / "日誌比對結果.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), "utf-8")
    for k, v in R.items():
        print(k, {a: (np.round(b, 3).tolist() if not isinstance(b, dict) else b) for a, b in v.items() if a not in ("年齡別三類", "年齡別潛在")} if isinstance(v, dict) else round(v, 3))


if __name__ == "__main__":
    if "--figure" not in sys.argv:
        main()
    figure()
