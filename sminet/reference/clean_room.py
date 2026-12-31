# -*- coding: utf-8 -*-
"""社會分身點二分網絡：規範2.6版之無塵室實作。

本檔只依據規範2.6版的條文（第3至8.1節，spec.md）寫成，撰寫過程沒有閱讀任何其他實作、
測試或對話紀錄。參數為表3的預設值，直接寫在程式中；只使用標準函式庫與NumPy。
2.7版的條文與生成邏輯都沒有改變，因此只依新的表3，把20–24歲的就學機率（STU_P）由0.363更新為0.505，
其餘內容維持原樣。2.8版補強A-11、A-14與A-17，由另一個只閱讀規範第3至5節的代理更新axioms，生成程序未動。

條文需要選擇解讀之處，採用的解讀如下：

 1. F-4的「候選經營者」：G-13先以此詞指全部合格的就業者，之後每戶只保留一人。本檔以
    「每戶只保留一人之後的K人」計數，否則T-09所稱「F-4保證保母足夠」不成立。
 2. G-13的「其餘的候選者」：包含選保母時因家中有送托幼兒而略過的人。
 3. G-09的「上班族與業務員之λ=1」批次：只含f*≥2者；f*=1的上班族沒有職位，也不消耗亂數流11。
 4. G-09的「已連結的場所」：以在籍的連結計算，與當天是否外出無關；「自己家中的商店或工作室」
    適用於該戶的每一名同住者，不限於經營者。
 5. G-09的部門迴圈：每抽一個部門之後才檢查三個停止條件。
 6. 冪次x^(-α)以雙精度pow(float(x), -α)計算；D-13的權重以q/(m̄·|I|)計算。規範沒有指定
    這些算式的浮點運算次序，不同寫法可能相差1個ulp。
 7. G-01的p_ltc+p_jail與G-05的p_nur+p_sit以雙精度相加（取整約定第7點「其餘運算」）。
 8. A-15在A-06不成立時為「未定義」；因介面要求布林值，依蘊含式解讀回傳True。
 9. A-06、A-15等處的f_i依D-03由標籤不大於2的分身點計數，而不是取自G-08。
10. V-01至V-05：參數固定為表3預設值，不在執行時重複檢查；只檢查N與種子。
"""

from fractions import Fraction
from math import ceil, comb, erfc, floor, isfinite, sqrt
from numbers import Integral

import numpy as np


class Infeasible(Exception):
    """前置條件F-1至F-4不成立（第6.2節）。"""


# ───────────────────────── D-14 整數編碼 ─────────────────────────

ROLE_NAMES = ["CH", "ST", "TE", "WK", "FW", "HM", "EL", "SE", "NU", "DC", "IN", "CG", "OW"]
CH, ST, TE, WK, FW, HM, EL, SE, NU, DC, IN, CG, OW = range(13)

TYPE_NAMES = ["home", "dorm", "ltc", "jail", "class", "cram", "nursery", "sitter", "daycare",
              "dept", "rest", "shop", "clinic", "bar", "club", "bus", "museum", "gym", "rink",
              "cinema", "mall"]
CODE = {name: code for code, name in enumerate(TYPE_NAMES)}
(HOME, DORM, LTC, JAIL, CLASS, CRAM, NURSERY, SITTER, DAYCARE, DEPT) = range(10)
NO_BUSINESS = -1

# 第3.1節：型別的分類
OPEN = tuple(range(CODE["rest"], CODE["mall"] + 1))                    # 開放場所𝒪，依3.1節次序
RESIDENTIAL = frozenset({HOME, DORM, LTC, JAIL})                       # 家庭類ℋ
SUPERVISED = frozenset({LTC, JAIL, CRAM, NURSERY, DAYCARE})            # 𝒰
BUSINESS = frozenset({SITTER, DEPT, CODE["rest"], CODE["shop"], CODE["clinic"]})  # ℬ
WORK = frozenset({DEPT}) | frozenset(OPEN)                             # work


def _types(text):
    """把表2的型別名稱轉為代碼集合；work展開為{dept}∪𝒪。"""
    codes = set()
    for name in text.split():
        codes |= WORK if name == "work" else {CODE[name]}
    return frozenset(codes)


# 表2：角色 → (Θ(r,0), Θ(r,1), Θ(r,2), Ω(r), Γ(r)的首尾)
_TEMPLATE = {
    CH: ("home", "", "", "rest shop clinic bus museum gym rink cinema mall", (0, 0)),
    ST: ("home dorm", "class", "cram",
         "rest shop clinic club bus museum gym rink cinema mall", (0, 5)),
    TE: ("home", "class", "dept",
         "rest shop clinic bar bus museum gym rink cinema mall", (5, 12)),
    WK: ("home", "work", "work",
         "rest shop clinic bar bus museum gym rink cinema mall", (3, 13)),
    FW: ("home", "work", "",
         "dept rest shop clinic bar bus museum gym rink cinema mall", (3, 13)),
    HM: ("home", "", "", "rest shop clinic bar bus museum gym rink cinema mall", (3, 12)),
    EL: ("home", "", "", "rest shop clinic bus museum gym cinema mall", (13, 13)),
    SE: ("home", "", "", "rest shop clinic bus museum gym cinema mall", (13, 13)),
    NU: ("home", "nursery sitter", "",
         "rest shop clinic bus museum gym rink cinema mall", (0, 0)),
    DC: ("home", "daycare", "", "rest shop clinic bus museum gym cinema mall", (13, 13)),
    IN: ("ltc jail", "", "", "", (3, 13)),
    CG: ("home", "ltc jail cram nursery daycare", "",
         "rest shop clinic bar bus museum gym rink cinema mall", (5, 12)),
    OW: ("home", "", "", "rest shop clinic bar bus museum gym rink cinema mall", (4, 13)),
}
THETA = [[_types(_TEMPLATE[r][lam]) for lam in range(3)] for r in range(13)]
OMEGA = [_types(_TEMPLATE[r][3]) for r in range(13)]
GAMMA_AGE = [range(_TEMPLATE[r][4][0], _TEMPLATE[r][4][1] + 1) for r in range(13)]

ADULT = 4        # 成年：年齡組不小於4（第3.1節）
SENIOR = 13      # 65歲以上
LEVELS = range(5)  # 學制K、E、J、S、U
COLLEGE = 4


# ───────────────────────── 表3 參數預設值 ─────────────────────────

AGE_W = [833.8, 1203.0, 569.0, 968.6, 1094.4, 1442.3, 1562.0, 1563.0, 1887.6, 2003.2,
         1737.5, 1774.0, 1768.9, 4806.1]
HH_W = [15.62, 33.55, 23.68, 17.08, 6.12, 2.76, 0.81, 0.24, 0.14]
SOLO_ELDER = 0.156
STU_P = [0.666, 1.0, 1.0, 0.904, 0.505, 0.061, 0, 0, 0, 0, 0, 0, 0, 0]
LEVEL_W = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0],
           [0, 0, 0, 0.637, 0.363], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1]]
CLASS_SIZE = [20, 23.0, 26.3, 31.2, 40]
EMP_P = [0, 0, 0, 0.891, 0.876, 0.931, 0.891, 0.901, 0.874, 0.833, 0.786, 0.627, 0.435, 0.105]
TEAM_W = [1018, 3701, 6926]
TEAM_RNG = [[1, 1], [2, 9], [10, 29]]
FW_SHARE = 0.05
LTC_P = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0205]
JAIL_P = [0, 0, 0, 0, 0.0060, 0.0060, 0.0046, 0.0046, 0.0043, 0.0043, 0.0030, 0.0030,
          0.0019, 0.0006]
DORM_P = 0.467
CRAM_P = [0, 0.53, 0.429, 0.196, 0]
NURSERY_P = 0.141
SITTER_P = 0.103
DAYCARE_P = 0.0118
UNIT_SIZE = {DORM: 4, LTC: 6, JAIL: 10, CRAM: 15, NURSERY: 5, SITTER: 1.03, DAYCARE: 8}
OUT_P = [0.545, 0.80, 1.0, 0.863, 0.863, 0.517, 0.554, 0.554, 1.0, 1.0, 0, 1.0, 0.517]
OUT_CHILD = 1.0
MU = [1, 2, 3, 2, 2, 1, 1, 1, 2, 2, 1, 2, 1]
SD = [0, 0, 0.35, 0.35, 0, 0, 0, 0, 0, 0, 0, 0, 0]
F_LO = [1, 2, 2, 1, 2, 1, 1, 1, 2, 2, 1, 2, 1]
F_HI = [1, 3, 3, 3, 2, 1, 1, 1, 2, 2, 1, 2, 1]
W_TIME = [[12], [12, 7, 3], [12, 7, 3], [12, 8, 3], [12, 4], [12], [12], [12], [12, 7],
          [12, 7], [12], [12, 8], [12]]
W_ENERGY = [[2], [2, 5, 2], [2, 5, 2], [2, 6, 2], [2, 4], [2], [2], [2], [2, 3], [2, 3],
            [2], [2, 6], [2]]
W_MONEY = [[2], [2, 1, 1], [2, 1, 1], [2, 1, 1], [2, 1], [2], [2], [2], [2, 1], [2, 1],
           [2], [2, 1], [2]]
W_RAND = [1, 1, 1]
Q_MIN = [0.02, 1, 1]
BUD_ENERGY = [6, 19, 22, 23, 44, 18, 12, 10, 9, 9, 6, 23, 17]
BUD_MONEY = [5, 11, 17, 17, 44, 14, 11, 9, 6, 8, 5, 17, 16]
ALPHA = [2.5, 2.5, 2.5, 2.5, 1.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5]
DELTA = 1.0
GAMMA_PA = 1.0
VENUE_PC = 0.025
BETA = 2.0
C_MIN = 10
C_MAX = 1000
TYPE_W = [30, 30, 10, 5, 5, 5, 2, 4, 1, 2, 4]
TYPE_RNG = [[10, 400], [10, 200], [10, 120], [10, 160], [10, 120], [40, 120], [100, 1000],
            [100, 1000], [100, 600], [100, 600], [200, 1000]]
STAFF_RATE = 0.05
Q_CAP = 29
DEPT_GUEST = 4
HOME_SHOP_P = 0.20
STUDIO_PC = 0.008
HOME_STAFF = 4


# ───────────────────────── 亂數、排序與精確取整 ─────────────────────────

def _uniforms(seed, stream, size):
    """亂數約定第1點：第stream條流的前size個雙精度亂數。"""
    return np.random.default_rng([seed, stream]).random(size)


def _segments(seed, stream, parts, size):
    """亂數約定第2點：同一條流的連續區段，先取完a，再取b，依此類推。"""
    u = _uniforms(seed, stream, parts * size)
    return [u[p * size:(p + 1) * size] for p in range(parts)]


class _Sequential:
    """亂數約定第3點：依抽取次序使用的流（第2、10、11條）。"""

    def __init__(self, seed, stream):
        self._rng = np.random.default_rng([seed, stream])

    def next(self):
        return float(self._rng.random())


def _by_u(members, u):
    """「依u排序」：由小到大，相同時編號小者優先。"""
    return sorted(members, key=lambda i: (u[i], i))


def _exact(x):
    """取整約定第7點：以能還原該雙精度數的最短十進位表示作精確有理數。"""
    return Fraction(x) if isinstance(x, int) else Fraction(repr(float(x)))


def _ceil_mul(rate, n):
    return ceil(_exact(rate) * n)


def _round_half_up(rate, n):
    """⌊rate·n + 1/2⌋。"""
    return floor(_exact(rate) * n + Fraction(1, 2))


# ───────────────────────── D-10 至 D-13 抽樣算子 ─────────────────────────

class _Inv:
    """D-10 反函數抽樣：未正規化權重的雙精度累積和，與u乘總和比較。"""

    def __init__(self, weights):
        w = np.asarray(weights, dtype=np.float64)
        self.cum = np.cumsum(w)
        self.total = float(self.cum[-1]) if len(w) else 0.0
        if not (isfinite(self.total) and self.total > 0.0):
            raise ValueError("D-10：權重總和不是正的有限值")
        self.last = int(np.flatnonzero(w > 0)[-1])  # 乘積因捨入等於總和時的取值

    def __call__(self, u):
        j = int(np.searchsorted(self.cum, float(u) * self.total, side="right"))
        return j if j < len(self.cum) else self.last


def _power_law(alpha, m1, m2):
    """D-11 離散截斷冪次律；其值為m1+Inv。"""
    return _Inv([float(x) ** (-float(alpha)) for x in range(m1, m2 + 1)])


def _phi(z):
    """標準常態累積分布函數（D-12）。"""
    return 0.5 * erfc(-z / sqrt(2.0))


def _dtn(mu, sigma, lo, hi):
    """D-12 離散化截斷常態；其值為lo+Inv。"""
    if sigma == 0:
        return _Inv([1.0 if x == mu else 0.0 for x in range(lo, hi + 1)])
    return _Inv([_phi((x + 0.5 - mu) / sigma) - _phi((x - 0.5 - mu) / sigma)
                 for x in range(lo, hi + 1)])


def _team_sizes():
    """D-13 部門規模分布，規模由1至max I_c；其值為1+Inv。"""
    weights = [0.0] * max(hi for _, hi in TEAM_RNG)
    for q, (lo, hi) in zip(TEAM_W, TEAM_RNG):
        middle, length = (lo + hi) / 2.0, hi - lo + 1
        for x in range(lo, hi + 1):
            weights[x - 1] = float(q) / (middle * length)
    return _Inv(weights)


def k_max(r, f):
    """D-05 隨機分身點數上限，全程為精確有理數。"""
    bounds = []
    for budget, weights, w_r, q in (
            (1, W_TIME[r], W_RAND[0], Q_MIN[0]),
            (BUD_ENERGY[r], W_ENERGY[r], W_RAND[1], Q_MIN[1]),
            (BUD_MONEY[r], W_MONEY[r], W_RAND[2], Q_MIN[2])):
        used = sum((_exact(w) for w in weights[:f]), Fraction(0))
        b, w_r, q = _exact(budget), _exact(w_r), _exact(q)
        bounds.append(floor((b * w_r - q * used) / (q * w_r)))
    return max(0, min(bounds))


# ───────────────────────── 第6.2節 生成步驟（依表4次序） ─────────────────────────

def g_ages(n, seed):
    """表4第1列，G-01：年齡組與機構住民。"""
    ua, ub = _segments(seed, 1, 2, n)
    inv = _Inv(AGE_W)
    age = [inv(u) for u in ua]
    inst = [None] * n                       # None、LTC或JAIL
    for i, g in enumerate(age):
        if ub[i] < LTC_P[g]:
            inst[i] = LTC
        elif ub[i] < LTC_P[g] + JAIL_P[g]:
            inst[i] = JAIL
    return age, inst


def g_students(n, seed, age, inst):
    """表4第2列，G-04：學生、學制、住宿生與安親補習班x_i。"""
    ua, ub, uc, ud = _segments(seed, 4, 4, n)
    inv = [_Inv(row) for row in LEVEL_W]
    level = [None] * n                      # 非學生為None
    boarder = [False] * n
    x = [0] * n
    for i, g in enumerate(age):
        if inst[i] is None and ua[i] < STU_P[g]:
            level[i] = inv[g](ub[i])
            boarder[i] = level[i] == COLLEGE and bool(uc[i] < DORM_P)
            x[i] = int(ud[i] < CRAM_P[level[i]])
    return level, boarder, x


def g_households(seed, n_home):
    """表4第3列，G-02：各戶規模，最後一戶截尾。"""
    draw, inv = _Sequential(seed, 2), _Inv(HH_W)
    sizes, total = [], 0
    while total < n_home:
        size = min(1 + inv(draw.next()), n_home - total)
        sizes.append(size)
        total += size
    return sizes


def g_homes(n, seed, age, at_home, sizes):
    """表4第4列，G-03：住在家庭中的每個人所屬的家庭。"""
    ua, ub, uc = _segments(seed, 3, 3, n)
    residents = [i for i in range(n) if at_home[i]]
    home = [None] * n
    singles = [h for h, size in enumerate(sizes) if size == 1]
    multis = [h for h, size in enumerate(sizes) if size > 1]

    # 第一步：單人戶先由長者入住，其餘由20–64歲者遞補，兩群不合併重排
    old = [i for i in residents if age[i] == SENIOR]
    mid = [i for i in residents if ADULT <= age[i] < SENIOR]
    n_se = min(_round_half_up(SOLO_ELDER, sum(g == SENIOR for g in age)), len(singles), len(old))
    if len(mid) < len(singles) - n_se:
        raise Infeasible("F-1：住在家庭中的20–64歲人口不足以填滿其餘單人戶")
    chosen = _by_u(old, ua)[:n_se] + _by_u(mid, ua)[:len(singles) - n_se]
    for h, i in zip(singles, chosen):
        home[i] = h

    # 第二步：每個多人戶先分配一名成年人
    adults = [i for i in residents if home[i] is None and age[i] >= ADULT]
    if len(adults) < len(multis):
        raise Infeasible("F-2：剩餘的成年人少於多人戶數")
    for h, i in zip(multis, _by_u(adults, ub)):
        home[i] = h

    # 第三步：其餘的人依u(3c)排序，逐戶填滿剩餘席位
    rest = _by_u([i for i in residents if home[i] is None], uc)
    seats = [h for h in multis for _ in range(sizes[h] - 1)]
    for h, i in zip(seats, rest):
        home[i] = h
    return home


def g_employment(n, seed, age, inst, level, home, sizes):
    """表4第5列，G-05：就業者與未就業者的角色。care記錄NU的送托方式。"""
    ua, ub = _segments(seed, 5, 2, n)
    employed = [False] * n
    role = [None] * n
    care = [None] * n
    for i, g in enumerate(age):
        if inst[i] is not None:
            role[i] = IN
        elif level[i] is not None:
            role[i] = ST
        elif ua[i] < EMP_P[g]:
            employed[i] = True              # 角色留待G-06、G-13與G-07決定
        elif g == 0:
            if ub[i] < NURSERY_P:
                role[i], care[i] = NU, NURSERY
            elif ub[i] < NURSERY_P + SITTER_P:
                role[i], care[i] = NU, SITTER
            else:
                role[i] = CH
        elif g < SENIOR:
            role[i] = HM
        elif sizes[home[i]] == 1:
            role[i] = SE
        else:
            role[i] = DC if ub[i] < DAYCARE_P else EL
    return employed, role, care


def g_units(n, seed, age, inst, level, boarder, x, employed, role, care):
    """表4第6列，G-06：寢室、班級與照顧單元，及其成員與負責人。

    傳回單元清單（依場所編號次序，每個為型別、成員、負責人）與居家托育的編組。
    """
    ua, ub, uc = _segments(seed, 6, 3, n)
    everyone = range(n)

    def split(members, mean, u):
        """設⌈n_t/c_t⌉個單元，排序後第x位編入第x mod m_t個。"""
        if not members:
            return []
        m = ceil(Fraction(len(members)) / _exact(mean))
        ordered = _by_u(members, u)
        return [ordered[k::m] for k in range(m)]

    groups = [(DORM, [i for i in everyone if boarder[i]], UNIT_SIZE[DORM], uc),
              (LTC, [i for i in everyone if inst[i] == LTC], UNIT_SIZE[LTC], uc),
              (JAIL, [i for i in everyone if inst[i] == JAIL], UNIT_SIZE[JAIL], uc)]
    groups += [(CLASS, [i for i in everyone if level[i] == lv], CLASS_SIZE[lv], ua)
               for lv in LEVELS]
    groups += [(CRAM, [i for i in everyone if level[i] == lv and x[i]], UNIT_SIZE[CRAM], uc)
               for lv in LEVELS]
    groups += [(NURSERY, [i for i in everyone if care[i] == NURSERY], UNIT_SIZE[NURSERY], uc),
               (DAYCARE, [i for i in everyone if role[i] == DC], UNIT_SIZE[DAYCARE], uc)]
    units = [[kind, members, None]
             for kind, people, mean, u in groups for members in split(people, mean, u)]
    sitter_units = split([i for i in everyone if care[i] == SITTER], UNIT_SIZE[SITTER], uc)

    # 負責人：先為每一個班級取導師，再為每一個𝒰類單元取照顧與補教人員
    classes = [unit for unit in units if unit[0] == CLASS]
    supervised = [unit for unit in units if unit[0] in SUPERVISED]
    pool = _by_u([i for i in everyone if employed[i] and age[i] in GAMMA_AGE[TE]], ub)
    if len(pool) < len(classes) + len(supervised):
        raise Infeasible("F-3：可擔任負責人的就業者少於班級與𝒰類單元的總數")
    for unit, i in zip(classes + supervised, pool):
        unit[2] = i
        role[i] = TE if unit[0] == CLASS else CG
    return units, sitter_units


def g_venues(n, seed):
    """表4第7列，G-09：開放場所的(型別, 容量, 職位數)，依產生次序。"""
    count = _ceil_mul(VENUE_PC, n)
    ua, ub = _segments(seed, 9, 2, count)
    size_law = _power_law(BETA, C_MIN, C_MAX)
    venues = []
    for u_c, u_s in zip(ua, ub):
        c = C_MIN + size_law(u_c)
        kind = _Inv([q if lo <= c <= hi else 0 for q, (lo, hi) in zip(TYPE_W, TYPE_RNG)])(u_s)
        venues.append((OPEN[kind], c, min(c, Q_CAP, max(1, _ceil_mul(STAFF_RATE, c)))))
    return venues


def _shop_candidates(venues):
    """G-13的X_S：型別屬於ℬ且職位不超過Q̄_H的開放場所（產生次序的索引）。"""
    return [e for e, (kind, _, q) in enumerate(venues) if kind in BUSINESS and q <= HOME_STAFF]


def g_operators(n, seed, age, employed, role, care, home, sitter_units, venues):
    """表4第8列，G-13：三種營業家庭的經營者（保母、家庭商店、居家工作室）。"""
    u = _uniforms(seed, 15, n)
    eligible = [i for i in range(n)
                if employed[i] and role[i] is None and age[i] in GAMMA_AGE[OW]]
    candidates, seen = [], set()
    for i in _by_u(eligible, u):            # 每個家庭只保留排在最前面的一人
        if home[i] not in seen:
            seen.add(home[i])
            candidates.append(i)

    k_b = len(sitter_units)
    busy = {home[i] for i in range(n) if care[i] == SITTER}
    free = [i for i in candidates if home[i] not in busy]
    if len(free) < k_b:
        raise Infeasible("F-4：家中沒有送居家托育幼兒的候選經營者少於居家托育單元數")
    sitters = free[:k_b]
    taken = set(sitters)
    others = [i for i in candidates if i not in taken]

    k_s = min(_round_half_up(HOME_SHOP_P, len(venues)), len(_shop_candidates(venues)),
              len(candidates) - k_b)
    k_w = min(_round_half_up(STUDIO_PC, n), len(candidates) - k_b - k_s)
    shops, studios = others[:k_s], others[k_s:k_s + k_w]
    for i in sitters + shops + studios:
        role[i] = OW
    return sitters, shops, studios


def g_fieldworkers(n, seed, employed, role):
    """表4第9列，G-07：其餘就業者分為FW與WK。"""
    u = _uniforms(seed, 7, n)
    for i in range(n):
        if employed[i] and role[i] is None:
            role[i] = FW if u[i] < FW_SHARE else WK


def g_fixed_count(n, seed, role, x):
    """表4第10列，G-08：在籍固定分身點數f*。"""
    u = _uniforms(seed, 8, n)
    laws = [_dtn(MU[r], SD[r], F_LO[r], F_HI[r]) for r in range(13)]
    return [F_LO[role[i]] + laws[role[i]](u[i]) + x[i] for i in range(n)]


def g_departments(seed, role, f_star, venues, k_s, k_w):
    """表4第11列，G-09：各部門的規模（職位數），依產生次序。"""
    d_te = sum(r == TE and f == 3 for r, f in zip(role, f_star))
    demand = d_te + sum(f - 1 for r, f in zip(role, f_star) if r in (WK, FW)) + k_s + k_w
    draw, law = _Sequential(seed, 10), _team_sizes()
    slack = Q_CAP + HOME_STAFF
    dept_sum, small = 0, 0
    open_sum = sum(q for _, _, q in venues)
    depts = []
    while not (small >= k_w and dept_sum >= d_te + k_w + slack
               and open_sum + dept_sum >= demand + slack):
        q = 1 + law(draw.next())
        depts.append(q)
        dept_sum += q
        small += q <= HOME_STAFF
    return depts


def g_premises(seed, venues, depts, home, shops, studios):
    """表4第12列，G-13：選出移入家庭的開放場所與部門。

    傳回兩個對照：開放場所索引→家庭，部門索引→家庭。
    """
    u_shop = _uniforms(seed, 16, len(venues))
    u_studio = _uniforms(seed, 17, len(depts))
    shop_order = _by_u(_shop_candidates(venues), u_shop)
    dept_order = _by_u([d for d, q in enumerate(depts) if q <= HOME_STAFF], u_studio)
    return ({e: home[i] for e, i in zip(shop_order, shops)},
            {d: home[i] for d, i in zip(dept_order, studios)})


def _build_places(sizes, units, venues, depts, moved_venue, moved_dept, sitters, sitter_units,
                  home):
    """第12列完成後組合s、τ、C、Q（亂數約定第4點的場所編號）。

    另傳回work_eid：全部開放場所與部門依產生次序對應的場所編號，移入家庭者為該家庭。
    """
    places = [[HOME, NO_BUSINESS, size, size] for size in sizes]
    for kind, members, leader in units:
        seats = len(members) + (leader is not None)
        places.append([kind, NO_BUSINESS, seats, seats])

    work_eid = []
    stock = [(kind, c, q, moved_venue.get(e)) for e, (kind, c, q) in enumerate(venues)]
    stock += [(DEPT, q + DEPT_GUEST, q, moved_dept.get(d)) for d, q in enumerate(depts)]
    for kind, c, q, h in stock:
        if h is None:
            work_eid.append(len(places))
            places.append([kind, NO_BUSINESS, c, q])
        else:                               # 經營者同時是同住者與工作者，故減1
            work_eid.append(h)
            places[h] = [HOME, kind, sizes[h] + c - 1, sizes[h] + q - 1]
    for i, children in zip(sitters, sitter_units):
        h = home[i]
        seats = sizes[h] + len(children)
        places[h] = [HOME, SITTER, seats, seats]
    return places, work_eid


def g_posts(n, seed, role, f_star, venues, depts, moved_venue, moved_dept, home, work_eid):
    """表4第13列，G-09：教師、上班族與業務員的在籍職位。傳回(人, 標籤)→場所編號。"""
    draw = _Sequential(seed, 11)
    n_open = len(venues)
    remaining = np.array([q for _, _, q in venues] + depts, dtype=np.float64)
    own = {}                                # 家庭 → 移入該家庭的候選者索引
    for index, h in list(moved_venue.items()) + [(n_open + d, h) for d, h in moved_dept.items()]:
        remaining[index] -= 1               # 經營者占用1個職位
        own[h] = index

    first = [None] * n                      # 第一個職場的候選者索引
    posts = {}

    def assign(i, label, dept_only):
        weights = remaining.copy()
        if dept_only:
            weights[:n_open] = 0.0
        for index in (own.get(home[i]), first[i]):
            if index is not None:           # 排除該人已連結的場所
                weights[index] = 0.0
        index = _Inv(weights)(draw.next())
        remaining[index] -= 1
        posts[i, label] = work_eid[index]
        return index

    for i in range(n):                      # 教師之λ=2，限於部門
        if role[i] == TE and f_star[i] == 3:
            assign(i, 2, True)
    for i in range(n):                      # 上班族與業務員之λ=1
        if role[i] in (WK, FW) and f_star[i] >= 2:
            first[i] = assign(i, 1, False)
    for i in range(n):                      # 上班族之λ=2
        if role[i] == WK and f_star[i] == 3:
            assign(i, 2, False)
    return posts


def g_outing(n, seed, age, role):
    """表4第14列，G-10：當天是否外出。"""
    u = _uniforms(seed, 14, n)
    return [int(u[i] < (OUT_CHILD if role[i] == ST and age[i] <= 2 else OUT_P[role[i]]))
            for i in range(n)]


def g_random_count(n, seed, role, out, f):
    """表4第15列，G-11：隨機分身點目標數k_i=z_i-(f_i-1)。"""
    u = _uniforms(seed, 12, n)              # 無論是否用到，每人都占用一個
    laws, k = {}, [0] * n
    for i in range(n):
        if out[i]:
            key = role[i], f[i]
            if key not in laws:
                m1 = max(1, f[i] - 1)
                m2 = f[i] - 1 + k_max(role[i], f[i])
                laws[key] = m1, _power_law(ALPHA[role[i]], m1, m2)
            m1, law = laws[key]
            k[i] = m1 + law(u[i]) - (f[i] - 1)
    return k


def g_attach(seed, role, k, places, edges):
    """表4第16列，G-12：隨機分身點的偏好依附。就地補入edges，傳回未實現的造訪數。"""
    visits = [(i, j) for i in range(len(k)) for j in range(1, k[i] + 1)]   # (i,j)的字典序
    ua, ub = _segments(seed, 13, 2, len(visits))

    capacity = np.array([p[2] for p in places], dtype=np.int64)
    outward = np.array([p[0] if p[1] == NO_BUSINESS else p[1] for p in places])   # κ(e)
    present = np.zeros(len(places), dtype=np.int64)                               # n_e
    roots = np.zeros(len(places), dtype=np.int64)                                 # m_e
    for (_, e), label in edges.items():
        present[e] += 1
        roots[e] += label == 0
    discount = np.array([roots[e] - 1 if p[1] != NO_BUSINESS else 0
                         for e, p in enumerate(places)], dtype=np.int64)          # n_e-n^B_e
    linked = [[] for _ in k]
    for i, e in edges:
        linked[i].append(e)
    # 各角色κ(e)∈Ω(r)的場所，依編號遞增
    allowed = [np.flatnonzero(np.isin(outward, sorted(OMEGA[r]))) for r in range(13)]

    lost = 0
    for v in _by_u(range(len(visits)), ua):
        i, j = visits[v]
        pool = allowed[role[i]]
        weights = ((present[pool] - discount[pool]).astype(np.float64) + DELTA) ** GAMMA_PA
        weights[present[pool] >= capacity[pool]] = 0.0
        weights[np.isin(pool, linked[i])] = 0.0
        if not weights.any():               # Λ為空集合：造訪不實現，亂數略過不用
            lost += 1
            continue
        e = int(pool[_Inv(weights)(ub[v])])
        edges[i, e] = 2 + j
        linked[i].append(e)
        present[e] += 1
    return lost


def generate(N, seed):
    """生成程序𝒢（第6節），執行次序依表4。傳回(G, info)。"""
    if isinstance(N, bool) or not isinstance(N, Integral) or N < 1:
        raise ValueError("N必須為正整數")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("亂數種子必須為非負整數")
    n, seed = int(N), int(seed)

    age, inst = g_ages(n, seed)                                                    # 1
    level, boarder, x = g_students(n, seed, age, inst)                             # 2
    at_home = [inst[i] is None and not boarder[i] for i in range(n)]
    sizes = g_households(seed, sum(at_home))                                       # 3
    home = g_homes(n, seed, age, at_home, sizes)                                   # 4
    employed, role, care = g_employment(n, seed, age, inst, level, home, sizes)    # 5
    units, sitter_units = g_units(n, seed, age, inst, level, boarder, x, employed,
                                  role, care)                                      # 6
    venues = g_venues(n, seed)                                                     # 7
    sitters, shops, studios = g_operators(n, seed, age, employed, role, care, home,
                                          sitter_units, venues)                    # 8
    g_fieldworkers(n, seed, employed, role)                                        # 9
    f_star = g_fixed_count(n, seed, role, x)                                       # 10
    depts = g_departments(seed, role, f_star, venues, len(shops), len(studios))    # 11
    moved_venue, moved_dept = g_premises(seed, venues, depts, home, shops, studios)  # 12
    places, work_eid = _build_places(sizes, units, venues, depts, moved_venue, moved_dept,
                                     sitters, sitter_units, home)
    posts = g_posts(n, seed, role, f_star, venues, depts, moved_venue, moved_dept, home,
                    work_eid)                                                      # 13
    out = g_outing(n, seed, age, role)                                             # 14

    # 根分身點與標籤1、2的在籍連結；只有外出者保留標籤1與2（G-10）
    edges = {(i, h): 0 for i, h in enumerate(home) if h is not None}
    enrolled = dict(posts)
    for offset, (kind, members, leader) in enumerate(units):
        e = len(sizes) + offset
        for i in members:
            if kind in (DORM, LTC, JAIL):
                edges[i, e] = 0
            else:
                enrolled[i, 2 if kind == CRAM else 1] = e
        if leader is not None:
            enrolled[leader, 1] = e
    for i, children in zip(sitters, sitter_units):
        for child in children:
            enrolled[child, 1] = home[i]
    for (i, label), e in enrolled.items():
        if out[i]:
            edges[i, e] = label
    f = [f_star[i] if out[i] else 1 for i in range(n)]

    k = g_random_count(n, seed, role, out, f)                                      # 15
    lost = g_attach(seed, role, k, places, edges)                                  # 16

    graph = {
        "persons": [(i, int(age[i]), int(role[i]), int(out[i]), int(k[i])) for i in range(n)],
        "places": [(e, int(s), int(b), int(c), int(q)) for e, (s, b, c, q) in enumerate(places)],
        "mirrors": [(int(i), int(e), int(label)) for (i, e), label in sorted(edges.items())],
        "lost": int(lost),
    }
    info = {"f_star": f_star, "f": f, "household_sizes": sizes, "venues": venues,
            "departments": depts, "sitters": sitters, "shops": shops, "studios": studios,
            "enrolled": enrolled}
    return graph, info


# ───────────────────────── 導出量 ─────────────────────────

def _contact_degree(n, pairs):
    """D-09：至少有一個共同場所的他人數。pairs為(人, 場所)。"""
    members, linked = {}, [[] for _ in range(n)]
    for i, e in pairs:
        members.setdefault(e, []).append(i)
        linked[i].append(e)
    result = []
    for i in range(n):
        others = set()
        for e in linked[i]:
            others.update(members[e])
        others.discard(i)
        result.append(len(others))
    return result


def degree(G):
    """D-08、D-09：每人的接觸度d_i。"""
    return _contact_degree(len(G["persons"]), [(i, e) for i, e, _ in G["mirrors"]])


def lockdown_degree(G):
    """D-15：緊急狀態下，只保留根分身點時每人的接觸度。"""
    return _contact_degree(len(G["persons"]),
                           [(i, e) for i, e, label in G["mirrors"] if label == 0])


# ───────────────────────── 第5節 公理 ─────────────────────────

def axioms(G):
    """逐條判定A-01至A-18；A-15以「A-06⇒本文」的蘊含式判定。"""
    persons, places, mirrors = G["persons"], G["places"], G["mirrors"]
    age = [p[1] for p in persons]
    role = [p[2] for p in persons]
    out = [p[3] for p in persons]
    k = [p[4] for p in persons]
    kind = [p[1] for p in places]
    business = [p[2] for p in places]
    cap = [p[3] for p in places]
    quota = [p[4] for p in places]
    people, sites = range(len(persons)), range(len(places))

    open_house = [b != NO_BUSINESS for b in business]                               # τ(e)≠∅
    outward = [business[e] if open_house[e] else kind[e] for e in sites]            # κ(e)，D-16
    labels = [[] for _ in people]           # 每人的標籤
    roots_of = [[] for _ in people]         # 每人λ=0的場所
    links = [[] for _ in sites]             # 每個場所的(人, 標籤)
    for i, e, label in mirrors:
        labels[i].append(label)
        links[e].append((i, label))
        if label == 0:
            roots_of[i].append(e)
    f = [sum(label <= 2 for label in labels[i]) for i in people]                    # f_i，D-03
    z = [f[i] - 1 + k[i] for i in people]                                           # z_i，D-03
    n_all = [len(links[e]) for e in sites]                                          # n_e，D-06
    n_fixed = [sum(label <= 2 for _, label in links[e]) for e in sites]             # n^F_e
    residents = [[i for i, label in links[e] if label == 0] for e in sites]         # m_e之成員

    def leaders(e, wanted):
        return sum(label == 1 and role[i] == wanted for i, label in links[e])

    def role_consistent(i):
        r, hosts = role[i], roots_of[i]
        return (age[i] in GAMMA_AGE[r]
                and (r != SE or any(len(residents[e]) == 1 for e in hosts))
                and (r not in (EL, DC) or any(len(residents[e]) >= 2 for e in hosts))
                and (all(kind[e] != DORM for e in hosts)            # 住宿生15歲以上且無標籤2
                     or (age[i] >= 3 and 2 not in labels[i])))

    def outing_consistent(i):
        return ((out[i] == 1) == (z[i] >= 1)
                and (role[i] != IN or out[i] == 0)                  # 機構住民不外出
                and (role[i] not in (TE, CG) or out[i] == 1))       # 負責人必定到場

    result = {
        "A-01": all(labels[i].count(0) == 1 for i in people),
        "A-02": all(len(positive) == len(set(positive))
                    for positive in ([v for v in labels[i] if v > 0] for i in people)),
        "A-03": all(kind[e] in THETA[role[i]][0] for i, e, v in mirrors if v == 0),
        "A-04": all(outward[e] in THETA[role[i]][v] for i, e, v in mirrors if v in (1, 2)),
        "A-05": all(1 in labels[i] for i in people if 2 in labels[i]),
        "A-06": all(F_LO[role[i]] <= f[i] <= F_HI[role[i]] for i in people if out[i] == 1),
        "A-07": all(outward[e] in OMEGA[role[i]] for i, e, v in mirrors if v >= 3),
        "A-08": all(v - 2 <= k[i] for i, e, v in mirrors),
        "A-09": all(n_fixed[e] <= quota[e] for e in sites),
        "A-10": all(cap[e] >= 1 and 0 <= quota[e] <= cap[e] for e in sites),
        "A-11": (all(n_fixed[e] == quota[e] == cap[e] for e in sites
                     if kind[e] in RESIDENTIAL and not open_house[e])
                 and all(len(residents[e]) >= 1 for e in sites      # m_e≥1，含營業家庭
                         if kind[e] in RESIDENTIAL)),
        "A-12": all(any(age[i] >= ADULT for i in residents[e]) for e in sites
                    if kind[e] == HOME),
        "A-13": (all(leaders(e, TE) == 1 for e in sites if kind[e] == CLASS)
                 and all(leaders(e, CG) == 1 for e in sites if kind[e] in SUPERVISED)),
        "A-14": all(role_consistent(i) for i in people),
        "A-15": True,
        "A-16": all(n_all[e] <= cap[e] for e in sites),
        "A-17": all(outing_consistent(i) for i in people),
        "A-18": all((kind[e] == HOME or not open_house[e])
                    and sum(role[i] == OW for i in residents[e]) == int(open_house[e])
                    for e in sites),
    }
    if result["A-06"]:                      # 前置條件不成立時未定義，不計為違反
        limits = {}
        for i in people:
            if out[i] == 1:
                key = role[i], f[i]
                if key not in limits:
                    limits[key] = k_max(*key)
                if not 0 <= k[i] <= limits[key]:
                    result["A-15"] = False
                    break
    return result


def pair_count(G):
    """T-13第二式的右邊：Σ_e C(n_e, 2)。"""
    sizes = {}
    for _, e, _ in G["mirrors"]:
        sizes[e] = sizes.get(e, 0) + 1
    return sum(comb(size, 2) for size in sizes.values())
