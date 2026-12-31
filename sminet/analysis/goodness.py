"""適合度檢定：生成結果是否服從規範所定的理論分布。"""
from __future__ import annotations
import numpy as np
from scipy import stats
from ..core.generator import dtn_pmf, g_households, pl_pmf, team_pmf
from ..core.params import DC, DEPT, DORM, CRAM, EL, FW, HM, HOME, IN, NR, NU, CH, OPEN, ROLE_ZH, ST, TE, WK
from ..core.structure import fixed_count, kmax, public_capacity, public_type, visit_target

NAMES = {"年齡組": "G-01", "家庭規模": "G-02", "機構住民": "G-01", "就學": "G-04", "住宿": "G-04", "安親補習": "G-04", "托育": "G-05", "日照": "G-05", "固定數_TE": "G-08", "固定數_WK": "G-08",
         "場所容量": "G-09", "部門規模": "G-09", "外出": "G-10", "造訪數_WK": "G-11", "造訪數_ST": "G-11", "造訪數_FW": "G-11",
         "造訪數_HM": "G-11", "造訪數_EL": "G-11"}
LABEL = {f"{a}_{c}": f"{'固定分身點數' if a == '固定數' else '造訪場所數'}（{ROLE_ZH[r]}）" for a in ("固定數", "造訪數")
         for c, r in (("TE", TE), ("WK", WK), ("ST", ST), ("FW", FW), ("HM", HM), ("EL", EL))}


def chi_square(obs, prob):
    """卡方檢定；期望次數不足5的相鄰類別合併，無法檢定時回傳NaN。"""
    obs, prob = np.asarray(obs, float), np.asarray(prob, float)
    e = prob / prob.sum() * obs.sum()
    O_, E_, a, b = [], [], 0, 0
    for x, y in zip(obs, e):
        a += x
        b += y
        if b >= 5:
            O_.append(a)
            E_.append(b)
            a = b = 0
    if E_:
        O_[-1] += a
        E_[-1] += b
    return float(stats.chisquare(O_, E_).pvalue) if len(E_) > 1 else float("nan")


def share_test(groups):
    """多組二項比率的合併卡方檢定；groups為[(人數, 符合人數, 理論機率)]，期望次數不足5的組略過。"""
    z = [(y - n * q) ** 2 / (n * q * (1 - q)) for n, y, q in groups if n * min(q, 1 - q) >= 5]
    return float(stats.chi2.sf(sum(z), len(z))) if z else float("nan")


def p_values(p, w, seed=None):
    """各生成步驟的適合度p值。seed給定時才能檢定未截尾的家庭規模抽樣。"""
    f, go = fixed_count(w), w.o == 1
    P = {"年齡組": chi_square(np.bincount(w.g, minlength=14), p.age_w)}
    if seed is not None:
        n = int((w.s[w.me[w.ml == 0]] == HOME).sum())    # 住宿生與機構住民不屬於家庭
        P["家庭規模"] = chi_square(np.bincount(g_households(p, n, seed)[:-1], minlength=len(p.hh_w) + 1)[1:], p.hh_w)      # 最後一戶經截尾，不列入
    band, other = [w.g == b for b in range(14)], w.r != IN
    P["機構住民"] = share_test([(int(m.sum()), int((w.r[m] == IN).sum()), p.ltc_p[b] + p.jail_p[b]) for b, m in enumerate(band)])
    P["就學"] = share_test([(int((m & other).sum()), int((w.r[m] == ST).sum()), q) for m, q in zip(band, p.stu_p)])
    root = np.zeros(w.N, dtype=np.int64)
    root[w.mi[w.ml == 0]] = w.s[w.me[w.ml == 0]]
    at_cram = np.isin(np.arange(w.N), w.mi[w.s[w.me] == CRAM])
    pupils = [m & (w.r == ST) for m in band[:6]]
    P["住宿"] = share_test([(int(m.sum()), int((root[m] == DORM).sum()), q[4] / sum(q) * p.dorm_p) for m, q in zip(pupils, p.level_w)])
    P["安親補習"] = share_test([(int((m & go).sum()), int(at_cram[m & go].sum()), sum(a * b for a, b in zip(q, p.cram_p)) / sum(q)) for m, q in zip(pupils, p.level_w)])
    P["托育"] = share_test([(int(np.isin(w.r, (CH, NU)).sum()), int((w.r == NU).sum()), p.nursery_p + p.sitter_p)])
    P["日照"] = share_test([(int(np.isin(w.r, (EL, DC)).sum()), int((w.r == DC).sum()), p.daycare_p)])
    for r, c in ((TE, "TE"), (WK, "WK")):
        lo, hi = p.f_lo[r], p.f_hi[r]
        P[f"固定數_{c}"] = chi_square(np.bincount(f[(w.r == r) & go], minlength=hi + 1)[lo:], dtn_pmf(p.mu[r], p.sd[r], lo, hi))
    for r, c, b in ((WK, "WK", 2), (ST, "ST", 2), (FW, "FW", 2), (HM, "HM", 1), (EL, "EL", 1)):
        lo, hi = max(1, b - 1), b - 1 + kmax(p, r, b)
        z = visit_target(w)[(w.r == r) & (f == b) & go]
        P[f"造訪數_{c}"] = chi_square(np.bincount(z, minlength=hi + 1)[lo:], pl_pmf(p.alpha[r], lo, hi)) if hi > lo else float("nan")
    q = np.array([[p.outing(a, b) for b in range(14)] for a in range(NR)])
    grp = {(int(a), int(b)) for a, b in zip(w.r, w.g)}
    n = {}
    for a, b in grp:                                     # 以外出機率相同者為一組
        if 0 < q[a, b] < 1:
            m = (w.r == a) & (w.g == b)
            x, y = n.get((a, q[a, b]), (0, 0))
            n[(a, q[a, b])] = (x + int(m.sum()), y + int(w.o[m].sum()))
    P["外出"] = share_test([(x, y, pi) for (_, pi), (x, y) in n.items()])
    kap, C = public_type(w), public_capacity(w)          # 移入家庭者以對外型別與對外容量計，即G-09所抽得的數值（T-17）
    P["場所容量"] = chi_square(np.bincount(C[kap >= OPEN[0]], minlength=p.c_max + 1)[p.c_min:], pl_pmf(p.beta, p.c_min, p.c_max))
    P["部門規模"] = chi_square(np.bincount(C[kap == DEPT] - p.dept_guest, minlength=p.team_rng[-1][1] + 1)[1:], team_pmf(p))
    return P
