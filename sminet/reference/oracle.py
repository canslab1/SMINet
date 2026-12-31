"""字面實作：直接照README的量詞、集合與分數運算轉寫，作為core的獨立對照組。

不匯入core的任何運算，只共用params.py的參數值與表2、表3的查詢函數；其內容由verify.py第1項與README逐格比對。
刻意不求快，只適合小型人口。與core的主要差異：
    結構      以字典{(i,e): λ}表示，而非陣列
    份額      以精確分數計算，而非雙精度（D-04）
    cut-off   逐一測試k是否仍滿足最小資源量，而非取整公式（D-05）
    抽樣      逐項累加並比較，而非二分搜尋（D-10）
"""
import math
from decimal import Decimal
from fractions import Fraction as Fr
from itertools import combinations
import numpy as np                      # 僅用於取得同一條均勻亂數流
from ..core.params import (CH, ST, TE, WK, FW, HM, EL, SE, NU, DC, IN, CG, OW, HOME, DORM, LTC, JAIL, CLASS, CRAM, NURSERY, SITTER, DAYCARE,
                           DEPT, OPEN, RESIDENCE, STAFFED, UNITS, BUSINESS, NONE, ADULT, ELDER)


# ---------- 第4節：結構 ----------
class Lit:
    """以字典表示的𝔾；M: {(i,e): λ}"""
    def __init__(s, g, r, o, k, typ, biz, C, Q, M):
        s.g, s.r, s.o, s.k, s.typ, s.biz, s.C, s.Q, s.M = g, r, o, k, typ, biz, C, Q, M
        s.P, s.E = range(len(g)), range(len(typ))
        s.of, s.at = {i: {} for i in s.P}, {e: {} for e in s.E}
        for (i, e), l in M.items():
            s.of[i][e] = l
            s.at[e][i] = l


def from_world(w):
    """將core的陣列表示轉為字典表示，使兩套判定可作用於同一個網絡。"""
    L = lambda a: [int(x) for x in a]
    return Lit(L(w.g), L(w.r), L(w.o), L(w.k), L(w.s), L(w.t), L(w.C), L(w.Q),
               {(int(i), int(e)): int(l) for i, e, l in zip(w.mi, w.me, w.ml)})


def F(G, i):
    """F_i：第i人的固定分身點所在場所（D-03）。"""
    return {e for e, l in G.of[i].items() if l in (0, 1, 2)}


def FE(G, e):
    """F^e：場所e的固定成員（D-03）。"""
    return {i for i, l in G.at[e].items() if l in (0, 1, 2)}


def kap(G, e):
    """κ(e)：場所e的對外型別（D-16）。"""
    return G.typ[e] if G.biz[e] == NONE else G.biz[e]


def living(G, e):
    """以場所e為根分身點的人，人數即m_e（D-16）。"""
    return {i for i, l in G.at[e].items() if l == 0}


def visits(G, i):
    """z_i：當天預定造訪的根分身點以外場所數。"""
    return len(F(G, i)) - 1 + G.k[i]


def share(p, G, i, e, d):
    """x_{d,i,e}：人i分給場所e的第d種每日資源。"""
    wt = lambda l: p.weights(G.r[i], d)[l] if l <= 2 else p.w_rand[d]
    return Fr(p.budget(G.r[i], d) * wt(G.of[i][e]), sum(wt(l) for l in G.of[i].values()))


def k_max(p, r, f):
    """直接搜尋最大的k，使每一種資源分給各隨機分身點的份額都不低於最小耗用量。"""
    ok = lambda k: all(Fr(p.budget(r, d) * p.w_rand[d], sum(p.weights(r, d)[:f]) + k * p.w_rand[d])
                       >= Fr(Decimal(str(p.q_min[d]))) for d in (0, 1, 2))
    k = 0
    while ok(k + 1):
        k += 1
    return k


# ---------- 第5節：公理 ----------
def axioms(p, G):
    """逐條依量詞判定A-01至A-18；每一列的all、any與sum直接對應條文的∀、∃與計數。回傳格式與core.axioms.check相同。"""
    P, E = G.P, G.E
    R = {}
    R["A-01"] = all(sum(1 for l in G.of[i].values() if l == 0) == 1 for i in P)
    R["A-02"] = all(not (l > 0 and l == m) for i in P for (_, l), (_, m) in combinations(G.of[i].items(), 2))
    R["A-03"] = all(G.typ[e] in p.fixed_types(G.r[i], 0) for (i, e), l in G.M.items() if l == 0)
    R["A-04"] = all(kap(G, e) in p.fixed_types(G.r[i], l) for (i, e), l in G.M.items() if l in (1, 2))
    R["A-05"] = all((1 in G.of[i].values()) for i in P if 2 in G.of[i].values())
    R["A-06"] = all(p.f_lo[G.r[i]] <= len(F(G, i)) <= p.f_hi[G.r[i]] for i in P if G.o[i] == 1)
    R["A-07"] = all(kap(G, e) in p.random_types(G.r[i]) for (i, e), l in G.M.items() if l >= 3)
    R["A-08"] = all(l - 2 <= G.k[i] for (i, e), l in G.M.items())
    R["A-09"] = all(len(FE(G, e)) <= G.Q[e] for e in E)
    R["A-10"] = all(1 <= G.C[e] and 0 <= G.Q[e] <= G.C[e] for e in E)
    R["A-11"] = all(len(FE(G, e)) == G.Q[e] == G.C[e] for e in E if G.typ[e] in RESIDENCE and G.biz[e] == NONE) \
        and all(len(living(G, e)) >= 1 for e in E if G.typ[e] in RESIDENCE)
    R["A-12"] = all(any(l == 0 and G.g[i] >= ADULT for i, l in G.at[e].items()) for e in E if G.typ[e] == HOME)
    lead = lambda e, r: sum(1 for i, l in G.at[e].items() if l == 1 and G.r[i] == r)
    R["A-13"] = all(lead(e, TE) == 1 for e in E if G.typ[e] == CLASS) and all(lead(e, CG) == 1 for e in E if G.typ[e] in STAFFED)
    size = lambda i, q: any(l == 0 and q(len(living(G, e))) for e, l in G.of[i].items())
    R["A-14"] = all(G.g[i] in p.role_bands(G.r[i]) and (G.r[i] != SE or size(i, lambda c: c == 1))
                    and (G.r[i] not in (EL, DC) or size(i, lambda c: c >= 2)) for i in P) \
        and all(G.g[i] >= 3 and not any(x == 2 for x in G.of[i].values()) for (i, e), l in G.M.items() if l == 0 and G.typ[e] == DORM)
    R["A-15"] = all(0 <= G.k[i] <= k_max(p, G.r[i], len(F(G, i))) for i in P if G.o[i] == 1) if R["A-06"] else None
    R["A-16"] = all(len(G.at[e]) <= G.C[e] for e in E)
    R["A-17"] = all((G.o[i] == 1) == (len(F(G, i)) - 1 + G.k[i] >= 1) for i in P) \
        and all(G.o[i] == 0 for i in P if G.r[i] == IN) and all(G.o[i] == 1 for i in P if G.r[i] in (TE, CG))
    R["A-18"] = all(G.typ[e] == HOME for e in E if G.biz[e] != NONE) \
        and all(sum(1 for i in living(G, e) if G.r[i] == OW) == (1 if G.biz[e] != NONE else 0) for e in E)
    return R


# ---------- 第4節：衍生關係 ----------
def acquainted(G, i, j):
    """熟識關係（D-07）。"""
    return i != j and bool(F(G, i) & F(G, j))


def contact_weights(G):
    """接觸權重W_ij，只列大於0者（D-08）。"""
    W = {(i, j): len(set(G.of[i]) & set(G.of[j])) for i, j in combinations(G.P, 2)}
    return {k: v for k, v in W.items() if v}


def degrees(p, G, W):
    """d_i與超級節點集合，直接照D-09。"""
    d = {i: sum(1 for j in G.P if j != i and W.get((min(i, j), max(i, j)), 0) > 0) for i in G.P}
    eps = Fr(Decimal(str(p.eps_super)))
    return d, {i for i in G.P if sum(1 for j in G.P if d[j] > d[i]) < eps * len(d)}


# ---------- 第6節：生成 ----------
class U:
    """第step步的均勻亂數流，依序取用。"""
    def __init__(s, seed, step):
        s.r = np.random.default_rng([seed, step])

    def take(s, n):
        """依序取出n個亂數。"""
        return [float(s.r.random()) for _ in range(n)]


def Inv(w, u):
    """反函數抽樣（D-10）：逐項累加，回傳第一個使累積和大於u·總和的索引。"""
    tot, c = math.fsum(w), []
    for j, x in enumerate(w):
        c.append(x)
        if math.fsum(c) > u * tot:
            return j
    raise AssertionError


def Phi(x):
    """標準常態累積分布函數（D-12）；刻意採用erf，與core所用的erfc互為對照。"""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def gen(p, N, seed):
    """生成程序G-01至G-13的字面實作：以迴圈、字典與精確分數逐步執行，各段標題即為條號。回傳(結構, 未實現數)；前置條件不成立時拋出例外。"""
    P = range(N)
    # G-01 年齡；居住於長照或矯正機關者
    s1 = U(seed, 1)
    a, b = s1.take(N), s1.take(N)
    g = [Inv(p.age_w, u) for u in a]
    inst = {i: LTC if b[i] < p.ltc_p[g[i]] else JAIL for i in P if b[i] < p.ltc_p[g[i]] + p.jail_p[g[i]]}
    # G-04 就學、學制、住宿（dorm）與安親補習班（x2）
    s4 = U(seed, 4)
    a, b, c, d = s4.take(N), s4.take(N), s4.take(N), s4.take(N)
    lev, dorm, x2 = {}, set(), set()
    for i in P:
        if i not in inst and a[i] < p.stu_p[g[i]]:
            lev[i] = Inv(p.level_w[g[i]], b[i])
            if lev[i] == 4 and c[i] < p.dorm_p:
                dorm.add(i)
            if d[i] < p.cram_p[lev[i]]:
                x2.add(i)
    # G-02 家庭規模：逐戶抽取，最後一戶截尾；H為住在家庭中的人
    H = [i for i in P if i not in inst and i not in dorm]
    size, s2 = [], U(seed, 2)
    while sum(size) < len(H):
        size.append(1 + Inv(p.hh_w, s2.take(1)[0]))
    if size:
        size[-1] = len(H) - sum(size[:-1])
    # G-03 家庭成員：a、b、c即u^(3a)、u^(3b)、u^(3c)；zip的strict在人數不足時拋出例外，對應F-1、F-2
    s3 = U(seed, 3)
    a, b, c = s3.take(N), s3.take(N), s3.take(N)
    home = {}
    solo, multi = [h for h, z in enumerate(size) if z == 1], [h for h, z in enumerate(size) if z > 1]
    old = sorted((i for i in H if g[i] == ELDER), key=lambda i: a[i])
    nse = min(math.floor(Fr(Decimal(str(p.solo_elder))) * sum(1 for i in P if g[i] == ELDER) + Fr(1, 2)), len(solo), len(old))
    mid = sorted((i for i in H if ADULT <= g[i] < ELDER), key=lambda i: a[i])
    for h, i in zip(solo, old[:nse] + mid[:len(solo) - nse], strict=True):
        home[i] = h
    heads = sorted((i for i in H if g[i] >= ADULT and i not in home), key=lambda i: b[i])[:len(multi)]
    for h, i in zip(multi, heads, strict=True):
        home[i] = h
    seats = [h for h in multi for _ in range(size[h] - 1)]
    for h, i in zip(seats, sorted((i for i in H if i not in home), key=lambda i: c[i]), strict=True):
        home[i] = h
    # G-05 就業與其餘角色；care為幼兒與長者白天的去處
    s5 = U(seed, 5)
    a, b = s5.take(N), s5.take(N)
    r, emp, care = {}, [], {}
    for i in P:
        if i in inst:
            r[i] = IN
        elif i in lev:
            r[i] = ST
        elif a[i] < p.emp_p[g[i]]:
            emp.append(i)
        elif g[i] == 0:
            if b[i] < p.nursery_p:
                care[i] = NURSERY
            elif b[i] < p.nursery_p + p.sitter_p:
                care[i] = SITTER
            r[i] = NU if i in care else CH
        elif g[i] < ELDER:
            r[i] = HM
        elif size[home[i]] == 1:
            r[i] = SE
        else:
            if b[i] < p.daycare_p:
                care[i] = DAYCARE
            r[i] = DC if i in care else EL
    # G-06 班級、寢室與照顧單元；room[i, λ]為第i人標籤λ的單元。負責人最後選出，assert對應F-3
    s6 = U(seed, 6)
    a, b, c = s6.take(N), s6.take(N), s6.take(N)
    avg = dict(zip(UNITS, p.unit_size))
    todo = [(DORM, 0, dorm, avg[DORM], c)] + [(t, 0, {i for i in inst if inst[i] == t}, avg[t], c) for t in (LTC, JAIL)]
    todo += [(CLASS, 1, {i for i in lev if lev[i] == L}, p.class_size[L], a) for L in range(5)]
    todo += [(CRAM, 2, {i for i in x2 if lev[i] == L}, avg[CRAM], c) for L in range(5)]
    todo += [(t, 1, {i for i in care if care[i] == t}, avg[t], c) for t in (NURSERY, SITTER, DAYCARE)]
    kind, csize, room, baby = [], [], {}, {}               # baby[i]為第i名幼兒所屬保母的序號
    for t, lab, who, mean, key in todo:
        if who:
            x = sorted(who, key=lambda i: (key[i], i))
            m = math.ceil(len(x) / Fr(Decimal(str(mean))))
            if t == SITTER:
                baby = {i: q % m for q, i in enumerate(x)}
                continue
            for q, i in enumerate(x):
                room[i, lab] = len(kind) + q % m
            csize += [sum(1 for q in range(len(x)) if q % m == z) + (t != DORM) for z in range(m)]
            kind += [t] * m
    duty = [z for z, t in enumerate(kind) if t == CLASS] + [z for z, t in enumerate(kind) if t in STAFFED]
    lead = sorted((i for i in emp if g[i] in p.role_bands(TE)), key=lambda i: b[i])[:len(duty)]
    assert len(lead) == len(duty)
    # G-09 開放場所
    n = math.ceil(Fr(Decimal(str(p.venue_pc))) * N)
    s9 = U(seed, 9)
    a, b = s9.take(n), s9.take(n)
    caps = list(range(p.c_min, p.c_max + 1))
    typ, C, Q = [], [], []
    for x, y in zip(a, b):
        c = caps[Inv([v ** -p.beta for v in caps], x)]
        C.append(c)
        typ.append(OPEN[Inv([w if lo <= c <= hi else 0 for w, (lo, hi) in zip(p.type_w, p.type_rng)], y)])
        Q.append(min(c, p.q_cap, max(1, math.ceil(Fr(Decimal(str(p.staff_rate))) * c))))
    # G-13 經營者：每個家庭只留排序最前的一人；assert對應F-4
    a, line = U(seed, 15).take(N), []
    for i in sorted((i for i in emp if g[i] in p.role_bands(OW) and i not in lead), key=lambda i: (a[i], i)):
        if home[i] not in [home[j] for j in line]:
            line.append(i)
    KB = len(set(baby.values()))
    nanny = [i for i in line if home[i] not in {home[j] for j in baby}][:KB]
    assert len(nanny) == KB
    line = [i for i in line if i not in nanny]
    XS = [z for z in range(n) if typ[z] in BUSINESS and Q[z] <= p.home_staff]
    KS = min(math.floor(Fr(Decimal(str(p.home_shop_p))) * n + Fr(1, 2)), len(XS), len(line))
    KW = min(math.floor(Fr(Decimal(str(p.studio_pc))) * N + Fr(1, 2)), len(line) - KS)
    boss = line[:KS + KW]                                  # 前KS名經營家庭商店，其後經營居家工作室
    # G-07 業務員；負責人與經營者最後寫入，故不受業務員抽籤影響
    a = U(seed, 7).take(N)
    for i in emp:
        r[i] = FW if a[i] < p.fw_share else WK
    for z, i in zip(duty, lead):
        r[i], room[i, 1] = TE if kind[z] == CLASS else CG, z
    for i in nanny + boss:
        r[i] = OW
    # G-08 在籍固定分身點數；ks為取值範圍，pr為未正規化的機率
    a, f = U(seed, 8).take(N), {}
    for i in P:
        q = r[i]
        ks = range(p.f_lo[q], p.f_hi[q] + 1)
        pr = [1.0 * (k == p.mu[q]) if p.sd[q] == 0 else
              Phi((k + .5 - p.mu[q]) / p.sd[q]) - Phi((k - .5 - p.mu[q]) / p.sd[q]) for k in ks]
        f[i] = ks[Inv(pr, a[i])] + (i in x2)
    # G-09 部門
    need_te = [i for i in P if r[i] == TE and f[i] == 3]
    need_1 = [i for i in P if r[i] in (WK, FW) and f[i] >= 2]
    need_2 = [i for i in P if r[i] in (WK, FW) and f[i] == 3]
    D = len(need_te) + len(need_1) + len(need_2) + KS + KW
    more = p.q_cap + p.home_staff
    top = p.team_rng[-1][1]
    pr = [sum(w / Fr(lo + hi, 2) / (hi - lo + 1) for w, (lo, hi) in zip(p.team_w, p.team_rng) if lo <= z <= hi)
          for z in range(1, top + 1)]
    s10 = U(seed, 10)
    while not (sum(1 for q in Q[n:] if q <= p.home_staff) >= KW and sum(Q[n:]) >= len(need_te) + KW + more and sum(Q) >= D + more):
        z = 1 + Inv([float(x) for x in pr], s10.take(1)[0])
        typ.append(DEPT)
        Q.append(z)
        C.append(z + p.dept_guest)
    # G-09 職位
    a, b = U(seed, 16).take(n), U(seed, 17).take(len(Q) - n)
    into = sorted(XS, key=lambda z: (a[z], z))[:KS]        # G-13：移入家庭的開放場所，接著是移入家庭的部門
    into += sorted((z for z in range(n, len(Q)) if Q[z] <= p.home_staff), key=lambda z: (b[z - n], z))[:KW]
    host = {z: home[i] for z, i in zip(into, boss, strict=True)}
    nh, base = len(size), len(size) + len(csize)
    spot, nxt = {}, base                                   # 各職場的場所編號；移入家庭者即該家庭的編號
    for z in range(len(Q)):
        spot[z] = host[z] if z in host else nxt
        nxt += z not in host
    M = {(i, nh + room[i, 0] if (i, 0) in room else home[i]): 0 for i in P}
    M.update({(i, nh + z): lab for (i, lab), z in room.items() if lab > 0})
    M.update({(i, home[nanny[z]]): 1 for i, z in baby.items()})
    left = [q - 1 if z in host else q for z, q in enumerate(Q)]
    jobs = [(i, 2) for i in need_te] + [(i, 1) for i in need_1] + [(i, 2) for i in need_2]
    for (i, lab), x in zip(jobs, U(seed, 11).take(len(jobs)), strict=True):
        e = Inv([q if (i, spot[z]) not in M and (r[i] != TE or typ[z] == DEPT) else 0
                 for z, q in enumerate(left)], x)
        left[e] -= 1
        M[i, spot[e]] = lab
    # G-13 家庭的營業別、容量與名額
    biz, hC, hQ = [NONE] * nh, list(size), list(size)
    for z, h in host.items():
        biz[h], hC[h], hQ[h] = typ[z], size[h] + C[z] - 1, size[h] + Q[z] - 1
    for z, i in enumerate(nanny):
        biz[home[i]] = SITTER
        hC[home[i]] = hQ[home[i]] = size[home[i]] + sum(1 for x in baby.values() if x == z)
    rest = [z for z in range(len(Q)) if z not in host]
    typ, C, Q = [HOME] * nh + kind + [typ[z] for z in rest], hC + csize + [C[z] for z in rest], hQ + csize + [Q[z] for z in rest]
    biz += [NONE] * (len(typ) - nh)
    # G-10 外出：未外出者只留下根分身點
    out = {}
    for i, x in zip(P, U(seed, 14).take(N)):
        pi = p.out_child if r[i] == ST and g[i] in (0, 1, 2) else p.out_p[r[i]]
        out[i] = 1 if x < pi else 0
        if not out[i]:
            f[i] = 1
            for e in [e for (j, e), l in M.items() if j == i and l > 0]:
                del M[i, e]
    # G-11 造訪場所數z；k＝z−(f−1)
    k = {}
    for i, x in zip(P, U(seed, 12).take(N)):
        k[i] = 0
        if out[i]:
            zs = [z for z in range(1, f[i] + k_max(p, r[i], f[i])) if z >= f[i] - 1]
            k[i] = zs[Inv([z ** -p.alpha[r[i]] for z in zs], x)] - (f[i] - 1)
    # G-12 偏好依附：sorted依u^(13a)排列造訪，wt為各場所的權重，不可行者為0
    n = {e: sum(1 for (_, x) in M if x == e) for e in range(len(typ))}
    kin = {e: sum(1 for (_, x), l in M.items() if x == e and l == 0) - 1 if biz[e] != NONE else 0 for e in n}      # 經營者以外的同住人數
    kp = [b if b != NONE else t for t, b in zip(typ, biz)]
    pairs = [(i, j) for i in P for j in range(1, k[i] + 1)]
    s13 = U(seed, 13)
    a, b = s13.take(len(pairs)), s13.take(len(pairs))
    lost = 0
    for _, i, j, y in sorted((x, i, j, y) for (i, j), x, y in zip(pairs, a, b)):
        wt = [float(n[e] - kin[e] + p.delta) ** p.gamma if kp[e] in p.random_types(r[i]) and (i, e) not in M and n[e] < C[e]
              else 0 for e in range(len(typ))]
        if not any(wt):
            lost += 1
            continue
        e = Inv(wt, y)
        M[i, e] = 2 + j
        n[e] += 1
    return Lit([g[i] for i in P], [r[i] for i in P], [out[i] for i in P], [k[i] for i in P], typ, biz, C, Q, M), lost
