"""由生成資料反推參數（截斷冪次律、偏好依附與離散常態的最大概似估計）。"""
from __future__ import annotations
import math
import numpy as np
from scipy import optimize
from ..core.generator import dtn_pmf
from ..core.params import FW, IN, NR, OPEN, WK
from ..core.structure import fixed_count, kmax, public_capacity, public_type, visit_target


def mle(nll, lo, hi):
    """單參數最大概似估計與標準誤（觀察訊息量之數值二階差分）。"""
    o = optimize.minimize_scalar(nll, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-7))
    h = 1e-3
    info = (nll(o.x + h) - 2 * nll(o.x) + nll(o.x - h)) / h ** 2
    return float(o.x), 1 / math.sqrt(info) if info > 0 else float("nan")


def _nll_random(p, w, f, sel, a):
    """造訪場所數z在冪次指數為a時的負對數概似（G-11）；a依(角色, 固定數)分組，因為各組的上下界不同。"""
    s = 0.0
    for r, b in {(int(x), int(y)) for x, y in zip(w.r[sel], f[sel])}:
        z = visit_target(w)[sel & (w.r == r) & (f == b)]
        x = np.arange(max(1.0, b - 1), b + kmax(p, r, b))
        s += a * np.log(z).sum() + len(z) * math.log((x ** -a).sum())
    return s


def estimate(p, w, trace=None, max_events=8000):
    """回傳{名稱: (估計值, 標準誤, 真值)}；樣本不足的參數略過。"""
    f, est, go = fixed_count(w), {}, w.o == 1
    others = (w.r != FW) & go
    same = {p.alpha[r] for r in range(NR) if r not in (FW, IN)}
    if len(same) == 1 and others.sum() > 30:
        est["alpha（非業務員）"] = (*mle(lambda a: _nll_random(p, w, f, others, a), 0.3, 6), same.pop())
    fw = (w.r == FW) & go
    if fw.sum() > 30:
        est["alpha（業務員）"] = (*mle(lambda a: _nll_random(p, w, f, fw, a), 0.05, 6), p.alpha[FW])
    C = public_capacity(w)[public_type(w) >= OPEN[0]]    # 含移入家庭的商店（T-17）
    if len(C) > 30:
        g = np.arange(p.c_min, p.c_max + 1.0)
        est["beta"] = (*mle(lambda b: b * np.log(C).sum() + len(C) * math.log((g ** -b).sum()), 0.05, 6), p.beta)
    if trace and len(trace) > 100:
        sub = trace[::max(1, len(trace) // max_events)]
        nll = lambda a: -sum(a * math.log(c + p.delta) - math.log(((v + p.delta) ** a).sum()) for v, c in sub)
        est["gamma"] = (*mle(nll, -1, 4), p.gamma)
    x = f[(w.r == WK) & go]
    if len(x) > 100 and p.sd[WK] > 0:
        lo, hi = p.f_lo[WK], p.f_hi[WK]
        nll = lambda t: -np.log(np.maximum(dtn_pmf(t, p.sd[WK], lo, hi)[x - lo], 1e-300)).sum()
        est["mu（一般上班族）"] = (*mle(nll, lo, hi), float(p.mu[WK]))
    return est
