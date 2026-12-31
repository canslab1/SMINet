r"""公理 A-01～A-18 的判定。

本檔對應README第5節。每一個函式判定一條公理，傳入參數p與網絡w，回傳True（成立）或False（違反）；
check一次判定全部公理，並處理A-15的前置條件。判定只讀取網絡，不會修改它。

程式採用逐人或逐場所計數的向量化寫法，與條文中的量詞等價：
    「對所有人」      .all()作用於長度N的陣列
    「對所有場所」    .all()作用於長度M的陣列
    「滿足某條件的個數」  np.bincount
與條文逐字對應的寫法見sminet/reference/oracle.py，兩者由verify.py逐一比對。
"""
from __future__ import annotations
import numpy as np
from .registry import spec
from .params import HOME, DORM, CLASS, STAFFED, RESIDENCE, TE, CG, EL, SE, DC, IN, OW, NONE, YOUTH, ADULT
from .structure import fixed_count, kmax, place_count, public_type, resident_count, visit_target


def _labels(w, pred):
    """每人滿足pred的分身點個數；pred為長度|𝓜|的布林陣列。"""
    return np.bincount(w.mi[pred], minlength=w.N)


@spec("A-01")
def a01(p, w):
    r"""每人恰有一個根分身點。

    ┌─ 規範 A-01
    │ **唯一根。** $`\forall i\in P:\;|\{e:(i,e)\in\mathcal{M},\lambda(i,e)=0\}|=1`$。
    └─
    """
    # 〈$|\{e:(i,e)\in\mathcal{M},\lambda(i,e)=0\}|=1$〉
    return bool((_labels(w, w.ml == 0) == 1).all())


@spec("A-02")
def a02(p, w):
    r"""同一人的正標籤不重複。

    ┌─ 規範 A-02
    │ **標籤單射。** $`\lambda(i,e)=\lambda(i,e')>0\Rightarrow e=e'`$。對每一個$`i`$，任何正標籤至多
    ┊ 出現一次。
    └─
    """
    m = w.ml > 0
    # 相異的(人, 標籤)組數等於正標籤總數，即〈任何正標籤至多出現一次〉
    return len(np.unique(np.stack([w.mi[m], w.ml[m]]), axis=1).T) == int(m.sum())


@spec("A-03")
def a03(p, w):
    r"""根分身點只能指向角色所容許的居住場所。先取相異的(角色, 型別)，再逐一查表。

    ┌─ 規範 A-03
    │ **根指向居住場所。** $`\lambda(i,e)=0\Rightarrow s(e)\in\Theta(r_i,0)`$。
    └─
    """
    # 〈$\lambda(i,e)=0\Rightarrow s(e)\in\Theta(r_i,0)$〉
    m = w.ml == 0
    return all(s in p.fixed_types(r, 0) for r, s in {(int(a), int(b)) for a, b in zip(w.r[w.mi[m]], w.s[w.me[m]])})


@spec("A-04")
def a04(p, w):
    r"""根以外的固定分身點，其場所的對外型別κ(e)符合表2的Θ。先取相異的(角色, 標籤, 對外型別)，再逐一查表。

    ┌─ 規範 A-04
    │ **固定型別。** $`\lambda(i,e)\in\{1,2\}\Rightarrow\kappa(e)\in\Theta(r_i,\lambda(i,e))`$。
    └─
    """
    # 〈$\lambda(i,e)\in\{1,2\}\Rightarrow\kappa(e)\in\Theta(r_i,\lambda(i,e))$〉
    return all(s in p.fixed_types(r, l) for r, l, s in
               {(int(a), int(b), int(c)) for a, b, c in zip(w.r[w.mi], w.ml, public_type(w)[w.me]) if b in (1, 2)})


@spec("A-05")
def a05(p, w):
    r"""固定標籤不跳號。

    ┌─ 規範 A-05
    │ **固定標籤連續。** $`\exists e:\lambda(i,e)=2\;\Rightarrow\;\exists e':\lambda(i,e')=1`$。若某
    ┊ 人有標籤2，則必有標籤1。
    └─
    """
    # 沒有人〈有標籤2〉而缺少標籤1
    return not ((_labels(w, w.ml == 2) > 0) & (_labels(w, w.ml == 1) == 0)).any()


@spec("A-06")
def a06(p, w):
    r"""外出者的固定分身點數在角色的上下界之內；未外出者由A-17規範。

    ┌─ 規範 A-06
    │ **固定數範圍。** $`o_i=1\Rightarrow\ell_{r_i}\le f_i\le h_{r_i}`$。
    └─
    """
    f = fixed_count(w)
    # 〈$o_i=1\Rightarrow\ell_{r_i}\le f_i\le h_{r_i}$〉
    return bool(((np.array(p.f_lo)[w.r] <= f) & (f <= np.array(p.f_hi)[w.r]))[w.o == 1].all())


@spec("A-07")
def a07(p, w):
    r"""隨機分身點的場所，其對外型別κ(e)符合表2的Ω；沒有營業的家庭因此不接受訪客。

    ┌─ 規範 A-07
    │ **隨機型別。** $`\lambda(i,e)\ge3\Rightarrow\kappa(e)\in\Omega(r_i)`$。
    └─
    """
    # 〈$\lambda(i,e)\ge3\Rightarrow\kappa(e)\in\Omega(r_i)$〉
    return all(s in p.random_types(r) for r, s in
               {(int(a), int(c)) for a, b, c in zip(w.r[w.mi], w.ml, public_type(w)[w.me]) if b >= 3})


@spec("A-08")
def a08(p, w):
    r"""隨機分身點的序號j=λ-2不超過目標數；標籤0、1、2時左式不大於0，自動成立。

    ┌─ 規範 A-08
    │ **隨機序號。** $`\lambda(i,e)-2\le k_i`$。
    └─
    """
    # 〈$\lambda(i,e)-2\le k_i$〉
    return bool((w.ml - 2 <= w.k[w.mi]).all())


@spec("A-09")
def a09(p, w):
    r"""各場所的固定成員數不超過名額。

    ┌─ 規範 A-09
    │ **固定名額。** $`\forall e:\;n^{\text{F}}_e\le Q_e`$。
    └─
    """
    # 〈$n^{\text{F}}_e\le Q_e$〉
    return bool((np.bincount(w.me[w.ml <= 2], minlength=w.M) <= w.Q).all())


@spec("A-10")
def a10(p, w):
    r"""容量與名額本身合理。

    ┌─ 規範 A-10
    │ **容量合法。** $`\forall e:\;C_e\ge1`$且$`0\le Q_e\le C_e`$。
    └─
    """
    # 〈$C_e\ge1$〉且〈$0\le Q_e\le C_e$〉
    return bool(((w.C >= 1) & (w.Q >= 0) & (w.Q <= w.C)).all())


@spec("A-11")
def a11(p, w):
    r"""沒有營業的居住場所都恰好住滿，且每個居住場所都有同住者。n為各場所的固定成員數n^F_e。

    ┌─ 規範 A-11
    │ **居住滿額。** 
    ┊ $`s(e)\in\mathcal{H}\wedge\tau(e)=\varnothing\Rightarrow n^{\text{F}}_e=Q_e=C_e`$；
    ┊ $`s(e)\in\mathcal{H}\Rightarrow m_e\ge1`$。沒有營業的居住場所恰好住滿，而且每個居住場所至少有
    ┊ 一名同住者。
    └─
    """
    live = np.isin(w.s, RESIDENCE) & (w.t == NONE)
    n = np.bincount(w.me[w.ml <= 2], minlength=w.M)
    # 〈$s(e)\in\mathcal{H}\wedge\tau(e)=\varnothing\Rightarrow n^{\text{F}}_e=Q_e=C_e$〉
    full = ((n == w.Q) & (w.Q == w.C))[live].all()
    # 〈$s(e)\in\mathcal{H}\Rightarrow m_e\ge1$〉：含營業家庭在內的全部居住場所
    return bool(full and (resident_count(w)[np.isin(w.s, RESIDENCE)] >= 1).all())


@spec("A-12")
def a12(p, w):
    r"""每個家庭至少有一名成年人。

    ┌─ 規範 A-12
    │ **家庭有成人。** $`s(e)=\text{home}\Rightarrow\exists i:\lambda(i,e)=0\wedge g_i\ge4`$。
    └─
    """
    m = (w.ml == 0) & (w.g[w.mi] >= ADULT)
    # 〈$\exists i:\lambda(i,e)=0\wedge g_i\ge4$〉
    return bool((np.bincount(w.me[m], minlength=w.M)[w.s == HOME] >= 1).all())


@spec("A-13")
def a13(p, w):
    r"""每個班級恰有一位導師到場，每個照顧單元恰有一位照顧與補教人員到場。

    ┌─ 規範 A-13
    │ **負責人唯一。** $`s(e)=\text{class}\Rightarrow|\{i:\lambda(i,e)=1,\;r_i=\text{TE}\}|=1`$；
    ┊ $`s(e)\in\mathcal{U}\Rightarrow|\{i:\lambda(i,e)=1,\;r_i=\text{CG}\}|=1`$。
    └─
    """
    first = lambda r: np.bincount(w.me[(w.ml == 1) & (w.r[w.mi] == r)], minlength=w.M)      # 各場所以第一固定分身點到場的r角色人數
    # 〈$s(e)=\text{class}\Rightarrow|\{i:\lambda(i,e)=1,\;r_i=\text{TE}\}|=1$〉；〈$s(e)\in\mathcal{U}\Rightarrow|\{i:\lambda(i,e)=1,\;r_i=\text{CG}\}|=1$〉
    return bool((first(TE)[w.s == CLASS] == 1).all() and (first(CG)[np.isin(w.s, STAFFED)] == 1).all())


@spec("A-14")
def a14(p, w):
    r"""角色與年齡、居住場所一致。one與many分別表示根分身點所在場所的同住人數恰為1人、至少2人。

    ┌─ 規範 A-14
    │ **角色一致。** $`g_i\in\Gamma(r_i)`$；
    ┊ $`r_i=\text{SE}\Rightarrow\exists e:\lambda(i,e)=0\wedge m_e=1`$；
    ┊ $`r_i\in\{\text{EL},\text{DC}\}\Rightarrow\exists e:\lambda(i,e)=0\wedge m_e\ge2`$；
    ┊ $`\lambda(i,e)=0\wedge s(e)=\text{dorm}\Rightarrow g_i\ge3\wedge\neg\exists e':\lambda(i,e')=2`$。
    ┊ 最後一式表示住宿生都在15歲以上，而且沒有第二固定分身點，亦即不參加補習。
    └─
    """
    # 〈$g_i\in\Gamma(r_i)$〉
    if not all(g in p.role_bands(r) for g, r in {(int(a), int(b)) for a, b in zip(w.g, w.r)}):
        return False
    root, m = w.ml == 0, resident_count(w)
    one = _labels(w, root & (m[w.me] == 1)) > 0           # 〈$m_e=1$〉
    many = _labels(w, root & (m[w.me] >= 2)) > 0          # 〈$m_e\ge2$〉
    boarder = w.mi[root & (w.s[w.me] == DORM)]            # 以宿舍寢室為根者
    second = _labels(w, w.ml == 2) > 0                    # 有第二固定分身點者
    # SE一個蘊含式，EL與DC共用一個蘊含式；〈$\lambda(i,e)=0\wedge s(e)=\text{dorm}\Rightarrow g_i\ge3$〉；〈$\neg\exists e':\lambda(i,e')=2$〉
    return bool((one | (w.r != SE)).all() and (many | ~np.isin(w.r, (EL, DC))).all()
                and (w.g[boarder] >= YOUTH).all() and not second[boarder].any())


@spec("A-15")
def a15(p, w):
    r"""外出者的隨機分身點目標數不超過資源決定的上限。前置條件由check負責。

    ┌─ 規範 A-15
    │ **資源截斷。** （前置：A-06對全體成立）$`o_i=1\Rightarrow0\le k_i\le k^{\max}(r_i,f_i)`$。
    └─
    """
    f = fixed_count(w)
    # 〈$o_i=1\Rightarrow0\le k_i\le k^{\max}(r_i,f_i)$〉
    return all(0 <= k <= kmax(p, r, b) for r, b, k in
               {(int(a), int(b), int(c)) for a, b, c, o in zip(w.r, f, w.k, w.o) if o})


@spec("A-16")
def a16(p, w):
    r"""任何場所一天的總人數不超過容量。

    ┌─ 規範 A-16
    │ **一日容量。** $`\forall e\in E:\;n_e\le C_e`$。一天之內到過該場所的總人數，不得超過一日容納人
    ┊ 數。
    └─
    """
    # 〈$n_e\le C_e$〉
    return bool((place_count(w) <= w.C).all())


@spec("A-17")
def a17(p, w):
    r"""外出狀態與預定造訪數一致，機構住民不外出，負責人必定到場；未外出者因此只有根分身點。

    ┌─ 規範 A-17
    │ **外出一致。** $`o_i=1\Leftrightarrow z_i\ge1`$；$`r_i=\text{IN}\Rightarrow o_i=0`$；
    ┊ $`r_i\in\{\text{TE},\text{CG}\}\Rightarrow o_i=1`$。後兩式表示機構住民不外出，教師、照顧與補教
    ┊ 人員則必定外出（V-03）；後者的固定分身點數至少為2，由A-05與A-06知其必有標籤1，亦即到場。由第一
    ┊ 式，未外出者$`f_i-1+k_i\le0`$；由A-01知$`f_i\ge1`$，又$`k_i\ge0`$，故$`f_i=1`$且$`k_i=0`$，再
    ┊ 由A-08知其只有根分身點。
    └─
    """
    # 〈$o_i=1\Leftrightarrow z_i\ge1$〉
    same = ((w.o == 1) == (visit_target(w) >= 1)).all()
    # 〈$r_i=\text{IN}\Rightarrow o_i=0$〉；〈$r_i\in\{\text{TE},\text{CG}\}\Rightarrow o_i=1$〉
    return bool(same and (w.o[w.r == IN] == 0).all() and (w.o[np.isin(w.r, (TE, CG))] == 1).all())


@spec("A-18")
def a18(p, w):
    r"""營業別只能賦予家庭，且每個營業家庭恰有一名以該處為根的自家經營者；沒有營業的場所則沒有。

    ┌─ 規範 A-18
    │ **營業家庭。** $`\tau(e)\ne\varnothing\Rightarrow s(e)=\text{home}`$；
    ┊ $`\forall e:\;|\{i:\lambda(i,e)=0,\;r_i=\text{OW}\}|=[\tau(e)\ne\varnothing]`$。每個營業家庭恰
    ┊ 有一名同住的自家經營者，沒有營業的場所則沒有。
    └─
    """
    owner = np.bincount(w.me[(w.ml == 0) & (w.r[w.mi] == OW)], minlength=w.M)
    # 〈$\tau(e)\ne\varnothing\Rightarrow s(e)=\text{home}$〉；〈$|\{i:\lambda(i,e)=0,\;r_i=\text{OW}\}|=[\tau(e)\ne\varnothing]$〉
    return bool((w.s[w.t != NONE] == HOME).all() and (owner == (w.t != NONE)).all())


AXIOMS = {f"A-{i:02d}": f for i, f in enumerate(
    (a01, a02, a03, a04, a05, a06, a07, a08, a09, a10, a11, a12, a13, a14, a15, a16, a17, a18), 1)}


def check(p, w):
    """判定全部公理，回傳{條號: True成立／False違反／None未定義}。網絡的各欄位須符合D-01的值域，由decode檢查。

    k^max(r,f)只在f屬於[ℓ_r,h_r]時有定義，因此A-06不成立時A-15記為None，不計為違反。
    """
    out = {k: AXIOMS[k](p, w) for k in AXIOMS if k != "A-15"}
    out["A-15"] = a15(p, w) if out["A-06"] else None      # k^max(r,f)只在f屬於[ℓ_r,h_r]時有定義
    return dict(sorted(out.items()))


def violated(res):
    """check結果中違反的條號；None不算違反。"""
    return tuple(k for k, v in res.items() if v is False)
