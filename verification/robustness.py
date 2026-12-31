#!/usr/bin/env python3
"""論文「穩固性」一節與README第10節所用的分析：參數敏感度、對照模型、人口規模、網絡之間的變異，以及年齡別接觸矩陣。

執行：python verification/robustness.py
輸出：verification/穩固性結果.json

    基準        400個預設參數的網絡
    逐一改變    每次只改一個假設參數，與預設參數以相同種子成對比較
    全域        以拉丁超立方抽樣同時改變22個調整量，計算偏等級相關係數
    對照模型    移除或替換一項機制；另有保留兩側分身點數而隨機重接的虛無模型
    規模        人口由1,000至60,000
    部門規模    官方「30人以上」職場拆成部門時的上限
"""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")      # 行程已並行，避免線性代數函式庫再開執行緒
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT.parent), str(OUT.parent / "tools")]
from check_results import fingerprint
from sminet.analysis.graph import sample_clustering, sample_distances
from sminet.core import relations as derive
from sminet.core.generator import generate
from sminet.core.params import FW, IN, NR, OPEN, Params, violations
from sminet.core.structure import fixed_count, place_count, public_type, random_count, visit_target

p = Params()
N = 10_000
ZERO = (0,) * 14
times = lambda x, f, low=0: tuple(max(low, y * f) for y in x)
whole = lambda x, f, low=0: tuple(max(low, int(round(y * f))) for y in x)
alpha = lambda a, b: tuple(b if r == FW else a for r in range(NR))
going = lambda d: tuple(x if x in (0, 1) else round(x + d, 4) for x in p.out_p)
spread = lambda s: tuple(s if x else 0 for x in p.sd)
LARGE = (0,) * 6 + (1,) * 5                             # 大型型別：博物館、運動場館、溜冰館、電影院與百貨商場


def build(gamma=p.gamma, delta=p.delta, beta=p.beta, a=2.5, b=1.5, nu=p.venue_pc, phi=p.fw_share, cmin=p.c_min, cmax=p.c_max, large=1.0, guest=p.dept_guest, rho=p.staff_rate, home=p.home_staff,
          dept=29, sigma=0.35, q0=0.02, load=1.0, body=1.0, eta=p.home_shop_p, unit=1.0, out=0.0, child=1.0):
    """由22個調整量組成一組完整的參數；涵蓋全部丙級（假設）參數，另有3個官方換算的參數。"""
    lo, hi, top = int(round(cmin)), int(round(cmax)), int(round(dept))
    rng = tuple((lo if x == p.c_min else x, hi if y == 1000 else min(y, hi)) for x, y in p.type_rng)
    return replace(p, gamma=gamma, delta=delta, beta=beta, alpha=alpha(a, b), venue_pc=nu, fw_share=phi, c_min=lo, c_max=hi, type_rng=rng, type_w=tuple(w * (large if k else 1) for w, k in zip(p.type_w, LARGE)),
                   dept_guest=int(round(guest)), staff_rate=rho, home_staff=int(round(home)), team_rng=(*p.team_rng[:2], (10, top)), q_cap=top, sd=spread(sigma), q_min=(q0, 1, 1), home_shop_p=eta,
                   w_time=tuple(whole(x, load) for x in p.w_time), w_energy=tuple(whole(x, load, 1) for x in p.w_energy), w_money=tuple(whole(x, load, 1) for x in p.w_money),
                   bud_energy=whole(p.bud_energy, body), bud_money=whole(p.bud_money, body), unit_size=times(p.unit_size, unit, 1), out_p=going(out), out_child=child)


SINGLE = {     # 名稱: (參數, 低值, 高值)；預設值見build
    "偏好依附指數γ": ("gamma", 0.5, 1.5), "基礎吸引力δ": ("delta", 0.5, 5.0), "容量指數β": ("beta", 1.5, 2.5), "容量下限": ("cmin", 5, 20), "容量上限": ("cmax", 500, 2000), "大型型別的權重（倍）": ("large", 0.25, 4.0),
    "每人開放場所數ν": ("nu", 0.020, 0.030), "造訪指數α": ("a", 2.0, 3.0), "業務員造訪指數α": ("b", 1.2, 2.5), "業務員比率φ": ("phi", 0.025, 0.10), "每次造訪最少時間": ("q0", 0.01, 0.04),
    "固定去處的資源權重（倍）": ("load", 0.5, 1.5), "體力與金錢預算（倍）": ("body", 0.75, 1.25), "職位數標準差σ": ("sigma", 0.20, 0.60), "部門規模上限": ("dept", 19, 49), "部門訪客空間": ("guest", 0, 8), "員工比率ρ": ("rho", 0.03, 0.08),
    "可設在住家的職位上限": ("home", 2, 8), "商店設在住家比率η": ("eta", 0.10, 0.40), "照顧單元人數（倍）": ("unit", 0.75, 1.50), "外出率（增減）": ("out", -0.05, 0.05), "未滿15歲學生外出率": ("child", 0.80, 1.0)}
GLOBAL = {k: v[1:] for k, v in SINGLE.items()}
DEPARTMENT = (19, 29, 49, 99)                            # 部門規模上限；官方只有「30人以上」一級，99代表整個中型職場彼此熟識
CONTROL = {
    "完整模型": p, "無偏好依附": build(gamma=0.0), "容量相同": replace(p, c_min=50, c_max=50), "無偏好依附且容量相同": replace(p, c_min=50, c_max=50, gamma=0.0), "無家庭商店與工作室": replace(p, home_shop_p=0, studio_pc=0),
    "無廣義固定場所": replace(p, ltc_p=ZERO, jail_p=ZERO, dorm_p=0, cram_p=(0,) * 5, nursery_p=0, sitter_p=0, daycare_p=0)}
SCALE = {1000: 48, 3000: 48, 10000: 24, 30000: 12, 60000: 12}
KEYS = ("平均接觸人數", "接觸人數中位數", "緊密接觸人數", "最大連通群體", "前20%的接觸占比", "業務員占超級節點", "群聚係數", "變異係數", "未實現比率", "業務員占人口")


def giant(W):
    """最大連通群體中的人。"""
    comp = connected_components(W, directed=False)[1]
    return np.flatnonzero(comp == np.bincount(comp).argmax())


def outcome(w, lost, q, seed):
    """一個網絡的主要結果，次序同KEYS。"""
    W = derive.contacts(w)
    d = derive.contact_degree(W)
    near = derive.contact_degree(derive.split_contacts(W, derive.acquaintance(w))[0])
    top = np.sort(d)[::-1]
    return [d.mean(), np.median(d), near.mean(), len(giant(W)) / w.N, top[:w.N // 5].sum() / d.sum(), (w.r[derive.super_nodes(q, d)] == FW).mean(),
            sample_clustering(W, seed)[1].mean(), d.std() / d.mean(), lost / max(1, w.k.sum()), (w.r == FW).mean()]


def simulate(a):
    """(參數, 人口, 種子) → 主要結果。"""
    q, n, seed = a
    return [float(x) for x in outcome(*generate(q, n, seed), q, seed)]


def baseline(seed):
    """基準網絡：主要結果，加上短文與論文表格所用的其他指標。"""
    w, lost = generate(p, N, seed)
    W = derive.contacts(w)
    d = derive.contact_degree(W)
    adult = (w.g >= 3) & (w.r != IN)
    z = visit_target(w)[adult]
    lock = derive.contact_degree(derive.contacts(derive.lockdown(w)))
    shop = public_type(w) >= OPEN[0]
    c, far = sample_clustering(W, seed)[1], sample_distances(w.mi, w.me, giant(W), N, seed)
    more = {"未外出": (z == 0).mean(), "造訪1處": (z == 1).mean(), "造訪2處以上": (z >= 2).mean(), "造訪2處": (z == 2).mean(), "造訪3處": (z == 3).mean(), "造訪4處以上": (z >= 4).mean(),
            "當天固定分身點": fixed_count(w).mean(), "隨機分身點": random_count(w).mean(), "場所總數": w.M, "禁止外出時接觸人數": lock.mean(), "接觸人數最大值": d.max(),
            "平均路徑長度": far.mean(), "群聚係數的抽樣誤差": c.std(ddof=1) * ((1 - len(c) / N) / len(c)) ** .5, "平均路徑長度的抽樣誤差": far.std(ddof=1) / len(far) ** .5, "額滿場所比率": (place_count(w) == w.C)[shop].mean()}
    return {**dict(zip(KEYS, outcome(w, lost, p, seed))), **{k: float(v) for k, v in more.items()}}


def rewired(seed):
    """虛無模型：保留每個人與每個場所的分身點數，隨機重接；回傳原網絡與重接後的(平均接觸人數, 中位數, 群聚係數, 最大連通群體, 平均路徑長度)。"""
    w, _ = generate(p, N, seed)
    rng = np.random.default_rng([99, seed])
    e = rng.permutation(w.me)
    for _ in range(200):                                  # 同一人重複連到同一場所時，與隨機的另一條交換，直到沒有重複
        key = w.mi * w.M + e
        order = np.argsort(key, kind="stable")
        dup = order[1:][key[order][1:] == key[order][:-1]]
        if not len(dup):
            break
        other = rng.integers(len(e), size=len(dup))
        for x, y in zip(dup, other):
            e[x], e[y] = e[y], e[x]
    out = []
    for me in (w.me, e):
        B = sparse.csr_matrix((np.ones(len(me), np.int32), (w.mi, me)), shape=(w.N, w.M))
        W = sparse.triu(B @ B.T, 1).tocsr()
        d = derive.contact_degree(W)
        most = giant(W)
        out.append([float(d.mean()), float(np.median(d)), float(sample_clustering(W, seed)[1].mean()), len(most) / w.N, float(sample_distances(w.mi, me, most, w.N, seed).mean())])
    return out, len(dup)


def mixing(seed):
    """年齡別接觸矩陣：第a列第b欄為a組的人平均接觸多少名b組的人；依序為全部與緊密接觸。"""
    w, _ = generate(p, N, seed)
    W = derive.contacts(w)
    out = []
    for M in (W, derive.split_contacts(W, derive.acquaintance(w))[0]):
        c = M.tocoo()
        T = np.zeros((14, 14))
        np.add.at(T, (w.g[c.row], w.g[c.col]), 1)
        np.add.at(T, (w.g[c.col], w.g[c.row]), 1)
        out.append(T / np.maximum(1, np.bincount(w.g, minlength=14))[:, None])
    return out


def prcc(X, y):
    """每一個輸入與輸出的偏等級相關係數：先取等級，再各自扣除其他輸入的線性影響。"""
    R, v = stats.rankdata(X, axis=0), stats.rankdata(y)
    out = []
    for j in range(X.shape[1]):
        Z = np.c_[np.ones(len(v)), np.delete(R, j, 1)]
        res = lambda t: t - Z @ np.linalg.lstsq(Z, t, rcond=None)[0]
        out.append(float(stats.pearsonr(res(R[:, j]), res(v))[0]))
    return out


def main():
    """並行執行全部分析並寫出結果檔。"""
    t0 = time.time()
    names, seeds = list(SINGLE), 24
    single = [(n, side, build(**{SINGLE[n][0]: SINGLE[n][1 + side]})) for n in names for side in (0, 1)]
    control = [(n, q) for n, q in CONTROL.items() if n != "完整模型"]
    keys, draws = list(GLOBAL), 1500
    U = stats.qmc.LatinHypercube(len(keys), rng=np.random.default_rng(20261230)).random(draws)
    lo, hi = np.array([GLOBAL[k] for k in keys]).T
    X = lo + U * (hi - lo)
    lhs = [build(**{SINGLE[k][0]: float(v) for k, v in zip(keys, row)}) for row in X]
    bad = [n for n, *_, q in single + [(n, 0, q) for n, q in control] if violations(q)] + [i for i, q in enumerate(lhs) if violations(q)]
    assert not bad, bad
    with Pool() as pool:
        big = {n: pool.map_async(simulate, [(p, n, 7000 + s) for s in range(c)], chunksize=1) for n, c in sorted(SCALE.items(), reverse=True)}
        base = pool.map_async(baseline, range(400), chunksize=2)
        one = pool.map_async(simulate, [(q, N, s) for *_, q in single for s in range(seeds)], chunksize=2)
        dep = pool.map_async(simulate, [(build(dept=x), N, s) for x in DEPARTMENT for s in range(seeds)], chunksize=2)
        ctl = pool.map_async(simulate, [(q, N, s) for _, q in control for s in range(seeds)], chunksize=2)
        ref = pool.map_async(simulate, [(p, N, s) for s in range(seeds)], chunksize=1)
        glo = pool.map_async(simulate, [(q, N, 10000 + i) for i, q in enumerate(lhs)], chunksize=2)
        null = pool.map_async(rewired, range(seeds), chunksize=1)
        mix = pool.map_async(mixing, range(seeds), chunksize=1)
        B, R0 = base.get(), np.array(ref.get())
        S = np.array(one.get()).reshape(len(single), seeds, -1)
        E = np.array(dep.get()).reshape(len(DEPARTMENT), seeds, -1)
        C = np.array(ctl.get()).reshape(len(control), seeds, -1)
        G, Z, M = np.array(glo.get()), null.get(), np.array(mix.get())
        size = {n: np.array(h.get()) for n, h in big.items()}
    cell = lambda x: [round(float(x.mean()), 5), round(float(x.std(ddof=1) / len(x) ** .5), 5)]
    table = lambda A: {k: cell(A[:, j]) for j, k in enumerate(KEYS)}
    assert max(z[1] for z in Z) == 0, "重接後仍有重複"
    result = {
        "程式指紋": fingerprint(), "人口": N, "種子數": seeds, "指標": KEYS,
        "基準": {k: {"平均": round(float(np.mean([b[k] for b in B])), 5), "標準差": round(float(np.std([b[k] for b in B], ddof=1)), 5), "最小": min(b[k] for b in B), "最大": max(b[k] for b in B)} for k in B[0]},
        "基準各網絡": {k: [round(b[k], 5) for b in B] for k in ("平均接觸人數", "接觸人數中位數", "緊密接觸人數")},
        "預設": table(R0),
        "逐一改變": {n: {"範圍": SINGLE[n][1:], "低": table(S[2 * j]), "高": table(S[2 * j + 1]), "低差": table(S[2 * j] - R0), "高差": table(S[2 * j + 1] - R0)} for j, n in enumerate(names)},
        "全域": {"範圍": {k: GLOBAL[k] for k in keys}, "抽樣數": draws, "偏等級相關": {k: dict(zip(keys, [round(x, 4) for x in prcc(X, G[:, j])])) for j, k in enumerate(KEYS)},
               "分位數": {k: [round(float(v), 5) for v in np.percentile(G[:, j], (0, 2.5, 25, 50, 75, 97.5, 100))] for j, k in enumerate(KEYS)},
               "業務員占超級節點高於占人口的比率": round(float((G[:, KEYS.index("業務員占超級節點")] > G[:, KEYS.index("業務員占人口")]).mean()), 4),
               "未實現比率超過一成的比率": round(float((G[:, KEYS.index("未實現比率")] > 0.1).mean()), 4), "平均高於中位數的比率": round(float((G[:, 0] > G[:, 1]).mean()), 4),
               "前20%占比低於六成的比率": round(float((G[:, KEYS.index("前20%的接觸占比")] < 0.6).mean()), 4)},
        "部門規模上限": {str(x): table(E[j]) for j, x in enumerate(DEPARTMENT)},
        "對照模型": {"完整模型": table(R0), **{n: table(C[j]) for j, (n, _) in enumerate(control)}},
        "隨機重接": {k: {"原網絡": cell(np.array([z[0][0][j] for z in Z])), "重接後": cell(np.array([z[0][1][j] for z in Z]))} for j, k in enumerate(("平均接觸人數", "接觸人數中位數", "群聚係數", "最大連通群體", "平均路徑長度"))},
        "規模": {str(n): {"網絡數": len(x), **table(x)} for n, x in sorted(size.items())},
        "年齡別接觸": {k: np.round(M[:, j].mean(0), 4).tolist() for j, k in enumerate(("全部", "緊密"))},
    }
    (OUT / "穩固性結果.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    print(f"總耗時{time.time() - t0:.0f}秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
