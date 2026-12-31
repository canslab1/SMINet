r"""網絡的資料結構、資源份額、cut-off、場所人數、營業家庭與編碼：D-01～D-06、D-14、D-16。

本檔對應README第4節前半與第8.1節。所有數量都以一天為單位。
World只儲存D-01的原始量；f_i、v_i、z_i、份額、n_e、m_e等導出量一律由函式即時計算，因此不會與定義不一致。
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
import numpy as np
from .params import BUSINESS, BUSINESS_ZH, NONE, SITTER, TYPE_ZH
from .registry import spec


def dec(x):
    """將參數的十進位值轉為精確有理數，供取整運算使用（亂數約定第7項）。

    例如0.02在雙精度下並非恰好是1/50，直接計算(1-0.02×16)/0.02會得到33.99…而非34。
    """
    return Fraction(str(x))


@spec("D-01", "D-02")
@dataclass(eq=False)
class World:
    r"""社會分身點二分網絡𝔾。以等長的整數陣列表示各函數：索引即人或場所的編號，值即函數值。

    ┌─ 規範 D-01
    │ **社會分身點二分網絡。** 結構定義為
    │
    │ ```math
    │ \mathbb{G}=(P,E;\;g,r,o,k;\;s,\tau,C,Q;\;\mathcal{M},\lambda),
    │ ```
    │
    │ 其中$`g:P\to\mathcal{A}`$為年齡組，$`r:P\to\mathcal{R}`$為角色，$`o:P\to\{0,1\}`$表示當天是否
    ┊ 外出，$`k:P\to\mathbb{Z}_{\ge0}`$為隨機分身點的目標數；$`s:E\to\mathcal{S}`$為型別，
    ┊ $`\tau:E\to\mathcal{B}\cup\{\varnothing\}`$為營業別，$`C:E\to\mathbb{Z}`$為一日容納人數，即一
    ┊ 天之內場所可容納的總人數，$`Q:E\to\mathbb{Z}`$為固定成員名額；
    ┊ $`\mathcal{M}\subseteq P\times E`$為分身點集合。每一個$`(i,e)\in\mathcal{M}`$就是第$`i`$人在場
    ┊ 所$`e`$的一個社會分身點，因此分身點與二分圖的邊是同一個物件。由於$`\mathcal{M}`$是集合，同一人
    ┊ 在同一場所至多有一個分身點。$`s`$不必是單射，故同一型別可以有多個場所。人與場所各自由0起編號，
    ┊ 但屬於不相交的兩類節點；編號相同的人與場所是不同的節點。
    └─

    ┌─ 規範 D-02
    │ **分身點標籤。** $`\lambda:\mathcal{M}\to\mathbb{Z}_{\ge0}`$的意義為：$`\lambda=0`$是根分身
    ┊ 點，$`\lambda=1`$與$`\lambda=2`$是根以外的第一與第二固定分身點，$`\lambda=2+j`$（$`j\ge1`$）是
    ┊ 第$`j`$次預定造訪的隨機分身點。造訪若未實現（G-12），該標籤即不存在，因此隨機分身點的標籤不一
    ┊ 定連續。固定分身點指向一個人每天、或至少每個平日都會停留或前往的場所；隨機分身點指向時常或偶爾
    ┊ 造訪的場所。根分身點也屬於固定分身點，但有特別的意義：當外出與活動全面禁止時，它是這個人唯一可
    ┊ 以整天生活與睡眠的場所（D-15）。
    └─

    符號對照：
        g ↔ $g:P\to\mathcal{A}$：年齡組索引0～13
        r ↔ $r:P\to\mathcal{R}$：角色索引0～12
        o ↔ $o:P\to\{0,1\}$：當天是否外出
        k ↔ $k:P\to\mathbb{Z}_{\ge0}$：隨機分身點的目標數；實際實現數由random_count計算
        s ↔ $s:E\to\mathcal{S}$：型別代碼0～20，但不含sitter
        t ↔ $\tau:E\to\mathcal{B}\cup\{\varnothing\}$：營業別代碼，沒有營業者為-1
        C ↔ $C:E\to\mathbb{Z}$：一日容納人數
        Q ↔ $Q:E\to\mathbb{Z}$：固定成員名額
        mi, me ↔ $(i,e)\in\mathcal{M}$：第m個分身點連結第mi[m]人與第me[m]個場所
        ml ↔ $\lambda(i,e)$：第m個分身點的標籤
    """
    g: np.ndarray       # 長度N
    r: np.ndarray       # 長度N
    o: np.ndarray       # 長度N
    k: np.ndarray       # 長度N
    s: np.ndarray       # 長度M
    t: np.ndarray       # 長度M
    C: np.ndarray       # 長度M
    Q: np.ndarray       # 長度M
    mi: np.ndarray      # 長度|𝓜|，與me、ml逐項對應
    me: np.ndarray      # 長度|𝓜|
    ml: np.ndarray      # 長度|𝓜|

    @property
    def N(self):
        """人數|P|。"""
        return len(self.g)

    @property
    def M(self):
        """場所數|E|（不是分身點數；分身點數為len(mi)）。"""
        return len(self.s)

    def __eq__(self, o):
        """兩個網絡相同，若且唯若所有陣列逐元素相同。"""
        return all(np.array_equal(getattr(self, a), getattr(o, a)) for a in self.__dataclass_fields__)


@spec("D-03")
def fixed_count(w):
    r"""f_i：每人的固定分身點數（含根分身點）。

    ┌─ 規範 D-03
    │ **固定與隨機部分。** 定義
    │
    │ ```math
    │ F_i=\{e:(i,e)\in\mathcal{M},\lambda(i,e)\le2\},\quad 
    ┊ V_i=\{e:(i,e)\in\mathcal{M},\lambda(i,e)\ge3\},\quad E_i=F_i\cup V_i,
    │ ```
    │
    │ ```math
    │ f_i=|F_i|,\qquad v_i=|V_i|,\qquad F^e=\{i:(i,e)\in\mathcal{M},\lambda(i,e)\le2\},\qquad 
    ┊ n^{\text{F}}_e=|F^e|.
    │ ```
    │
    │ 第$`i`$人當天預定造訪的根分身點以外場所數為$`z_i=f_i-1+k_i`$，包含固定去處與隨機分身點。
    ┊ $`k_i-v_i`$是第$`i`$人未實現的造訪數，全體的總和$`\sum_i(k_i-v_i)`$稱為未實現造訪數。
    └─

    D-03的三個量分別由三個函式計算：f_i在此，v_i在random_count，z_i在visit_target。
    """
    return np.bincount(w.mi[w.ml <= 2], minlength=w.N)    # 〈$\lambda(i,e)\le2$〉者逐人計數


@spec("D-03")
def random_count(w):
    """v_i＝|V_i|：每人已實現的隨機分身點數（條文見fixed_count）。"""
    return np.bincount(w.mi[w.ml >= 3], minlength=w.N)    # 〈$\lambda(i,e)\ge3$〉者逐人計數


@spec("D-03")
def visit_target(w):
    """z_i：每人當天預定造訪的根分身點以外場所數（條文見fixed_count）。以目標數k_i計，不論是否實現。"""
    return fixed_count(w) - 1 + w.k                       # 〈$z_i=f_i-1+k_i$〉


@spec("D-04")
def shares(p, w, d):
    r"""每個分身點分得的第d種資源；d=0為時間（占一天的比例），1為體力，2為金錢。

    ┌─ 規範 D-04
    │ **每日資源份額。** 令$`d=0,1,2`$依序代表時間、體力與金錢。每人每日的時間預算$`b_{0,r}=1`$（
    ┊ 天），對所有人相同；體力與金錢的預算為$`b_{1,r}`$與$`b_{2,r}`$。固定分身點的權重為
    ┊ $`w_{d,r_i,\lambda(i,e)}`$，隨機分身點的權重為$`w^{\text{R}}_d`$，合記為$`w_d(i,e)`$。第$`i`$
    ┊ 人分給場所$`e\in E_i`$的份額為
    │
    │ ```math
    │ x_{d,i,e}=b_{d,r_i}\,\frac{w_d(i,e)}{\sum_{e'\in E_i}w_d(i,e')}.
    │ ```
    │
    │ 本式適用於滿足A-01與A-04，且固定分身點的標籤皆小於$`h_{r_i}`$的結構：此時每個標籤都有對應的權
    ┊ 重，且分母為正。$`x_{0,i,e}`$就是這個人在該場所停留的時間占一天的比例。例如一般上班族有家庭、
    ┊ 部門與1個隨機分身點時，三者的時間份額為12/21、8/21與1/21，約為13.7、9.1與1.1小時。
    └─

    符號對照：
        wt ↔ $w_d(i,e)$：各分身點的權重
        tot：各人的權重總和，即份額公式的分母
        b ↔ $b_{d,r}$：各人的預算
    回傳陣列與w.mi逐項對應。
    """
    wt = np.array([p.weights(int(w.r[i]), d)[l] if l <= 2 else p.w_rand[d]      # 〈固定分身點的權重為$w_{d,r_i,\lambda(i,e)}$，隨機分身點的權重為$w^{\text{R}}_d$〉
                   for i, l in zip(w.mi, w.ml)], dtype=float)
    tot = np.bincount(w.mi, wt, minlength=w.N)            # 分母Σw_d(i,e')：以實際存在的分身點加總
    b = np.array([p.budget(int(r), d) for r in w.r], dtype=float)
    return b[w.mi] * wt / tot[w.mi]


@spec("D-05")
@lru_cache(maxsize=None)
def kmax(p, r, f):
    r"""k^max(r,f)：角色r有f個固定分身點時，隨機分身點數的上限。

    ┌─ 規範 D-05
    │ **資源截斷。** 令$`W_d(r,f)=\sum_{\lambda<f}w_{d,r,\lambda}`$為固定分身點先行瓜分的權重。隨機
    ┊ 分身點數的上限為
    │
    │ ```math
    │ k^{\max}(r,f)=\max\Bigl\{0,\;\min_{d\in\{0,1,2\}}\Bigl\lfloor\frac{b_{d,r}\,w^{\text{R}}_d-q_d\,W_d(r,f)}{q_d\,w^{\text{R}}_d}\Bigr\rfloor\Bigr\}.
    │ ```
    │
    │ 此式就是cut-off的來源：它不是外加的常數，而是由每日資源守恆推導出來的（T-05）。在預設參數下，
    ┊ 一般上班族（$`f=2`$）的上限為14，外勤業務員為34，獨居老人為7。
    └─

    符號對照：
        W ↔ $W_d(r,f)$：固定分身點先行瓜分的權重
        wr ↔ $w^{\text{R}}_d$：隨機分身點的權重
        q ↔ $q_d$：最小耗用量
        b ↔ $b_{d,r}$：每日預算
    以有理數計算，取整沒有捨入誤差。結果只與(p, r, f)有關，故予記憶化。
    """
    best = None
    for d in range(3):                                    # 〈$d\in\{0,1,2\}$〉取最小值
        W, wr, q, b = sum(p.weights(r, d)[:f]), p.w_rand[d], dec(p.q_min[d]), p.budget(r, d)      # 〈$W_d(r,f)=\sum_{\lambda<f}w_{d,r,\lambda}$〉
        v = math.floor((b * wr - q * W) / (q * wr))
        best = v if best is None else min(best, v)
    return max(0, best)


@spec("D-06")
def place_count(w):
    r"""n_e：每個場所一天內的總人數。

    ┌─ 規範 D-06
    │ **場所人數。** $`n_e=|\{i:(i,e)\in\mathcal{M}\}|`$，即一天之內連結到場所$`e`$的總人數，不論到
    ┊ 達的時刻。
    └─
    """
    return np.bincount(w.me, minlength=w.M)               # 〈$n_e=|\{i:(i,e)\in\mathcal{M}\}|$〉


@spec("D-16")
def public_type(w):
    r"""κ(e)：場所的對外型別；營業家庭以營業別為準，其餘就是場所型別。

    ┌─ 規範 D-16
    │ **營業家庭。** 營業別$`\tau(e)\ne\varnothing`$的場所稱為營業家庭，即同住者在自己家中經營商店、
    ┊ 工作室或居家托育。場所的對外型別$`\kappa(e)`$與同住人數$`m_e`$為
    │
    │ ```math
    │ \kappa(e)=\begin{cases}\tau(e),&\tau(e)\ne\varnothing\\ 
    ┊ s(e),&\tau(e)=\varnothing\end{cases}\qquad m_e=|\{i:(i,e)\in\mathcal{M},\lambda(i,e)=0\}|.
    │ ```
    │
    │ 以隨機分身點到訪營業家庭的人稱為顧客，包括拜訪居家工作室的業務員。營業家庭的對外人數
    ┊ $`n^{\text{B}}_e`$與對外容量$`C^{\text{B}}_e`$只計經營者、員工、受托幼兒與顧客，不計經營者以外
    ┊ 的同住者：
    │
    │ ```math
    │ n^{\text{B}}_e=n_e-(m_e-1)[\tau(e)\ne\varnothing],\qquad 
    ┊ C^{\text{B}}_e=C_e-(m_e-1)[\tau(e)\ne\varnothing].
    │ ```
    │
    │ 上式以A-18為前提，即每個營業家庭恰有一名同住的經營者。其他場所的對外人數與對外容量就是$`n_e`$
    ┊ 與$`C_e`$。根、固定與隨機是分身點的性質，而不是場所的性質，因此同一個營業家庭可以同時接受同住
    ┊ 者的根分身點、員工或受托幼兒的固定分身點，以及顧客的隨機分身點。
    └─

    D-16的四個量分別由四個函式計算：κ(e)在此，m_e在resident_count，n^B_e在public_count，C^B_e在public_capacity。
    """
    return np.where(w.t != NONE, w.t, w.s)                # 〈$\kappa(e)$〉


@spec("D-16")
def resident_count(w):
    """m_e：以場所e為根分身點的人數，即同住人數（條文見public_type）。"""
    return np.bincount(w.me[w.ml == 0], minlength=w.M)    # 〈$m_e=|\{i:(i,e)\in\mathcal{M},\lambda(i,e)=0\}|$〉


def _family(w):
    """(m_e-1)[τ(e)≠∅]：營業家庭中經營者以外的同住人數；其他場所為0。"""
    return np.where(w.t != NONE, resident_count(w) - 1, 0)


@spec("D-16")
def public_count(w):
    """n^B_e：對外人數（條文見public_type）。"""
    return place_count(w) - _family(w)                    # 〈$n^{\text{B}}_e=n_e-(m_e-1)[\tau(e)\ne\varnothing]$〉


@spec("D-16")
def public_capacity(w):
    """C^B_e：對外容量（條文見public_type）。"""
    return w.C - _family(w)                               # 〈$C^{\text{B}}_e=C_e-(m_e-1)[\tau(e)\ne\varnothing]$〉


def place_name(w, e):
    """場所e的中文名稱；營業家庭依營業別命名，其餘依型別命名。只供圖表與介面顯示。"""
    return BUSINESS_ZH[int(w.t[e])] if w.t[e] != NONE else TYPE_ZH[w.s[e]]


# D-14：三張表的欄位次序與值域；(下界, 上界)，None表示無界。type不得為sitter、business限於𝓑與-1，由decode另行檢查；
# C_e與Q_e是否合理由A-10判定，不屬於編碼的值域
COLUMNS = {
    "persons": {"pid": (0, None), "age_band": (0, 13), "role": (0, 12), "out": (0, 1), "k_random": (0, None)},
    "places": {"eid": (0, None), "type": (0, 20), "business": (-1, 20), "capacity": (None, None), "fixed_quota": (None, None)},
    "mirrors": {"pid": (0, None), "eid": (0, None), "label": (0, None)},
}


@spec("D-14")
def encode(w):
    r"""編碼Φ：網絡→三張資料表。

    ┌─ 規範 D-14
    │ **編碼。** $`\Phi(\mathbb{G})`$為三張資料表，適用於各項數值都能以64位元帶號整數表示的結構。
    ┊ `persons(pid, age_band, role, out, k_random)`存放$`g,r,o,k`$，
    ┊ `places(eid, type, business, capacity, fixed_quota)`存放$`s,\tau,C,Q`$，
    ┊ `mirrors(pid, eid, label)`存放$`\mathcal{M}`$與$`\lambda`$。整數編碼為：`role`的0至12依序為
    ┊ CH、ST、TE、WK、FW、HM、EL、SE、NU、DC、IN、CG、OW；型別與營業別共用0至20的代碼，依序為home、
    ┊ dorm、ltc、jail、class、cram、nursery、sitter、daycare、dept、rest、shop、clinic、bar、club、
    ┊ bus、museum、gym、rink、cinema、mall；`type`不得為7，因為sitter不是場所型別；`business`為
    ┊ $`\mathcal{B}`$中的代碼，即7、9、10、11或12，沒有營業者為−1；`age_band`為年齡組索引0至13；
    ┊ `out`為1表示外出，0表示未外出；`k_random`存放目標數$`k_i`$，而非實現數$`v_i`$；`label`為D-02的
    ┊ 標籤。$`\Phi`$的值域由五個條件界定：欄位名稱與次序恰如上述；所有欄位為64位元帶號整數，且落於
    ┊ D-01所規定的值域；主鍵為自0起的連續整數；$`(pid,eid)`$不重複且外鍵在範圍內；`mirrors`依
    ┊ $`(pid,eid)`$遞增排列，此即正規排序。`decode`逐項檢查，不屬於值域的資料表一律拒絕，不做靜默修
    ┊ 補或轉型。同住人數、對外人數、資源份額、場所人數、熟識與接觸都是導出量，不另外儲存，因此不會出
    ┊ 現儲存值與定義不一致的情形。通過`decode`只表示編碼合格，不表示滿足公理；公理由A-01至A-18另行判
    ┊ 定。
    │
    │ 三張資料表不含參數與種子，但重新生成同一個網絡需要兩者，A-06與A-15的判定也需要參數。程式因此另
    ┊ 以`run.json`存放程式版本、人口數、種子、未實現造訪數與全部參數，讀取時參數須通過V-01至V-05。未
    ┊ 實現造訪數也可以由三張資料表求得，即$`\sum_i(k_i-v_i)`$（D-03）。
    └─

    符號對照：
        w ↔ $\mathbb{G}$：待編碼的網絡；回傳值即Φ(𝔾)
        o：使分身點依(pid, eid)遞增的排列
    """
    import pandas as pd                                   # 只有存取資料表時才需要pandas
    o = np.lexsort((w.me, w.mi))                          # 〈`mirrors`依$(pid,eid)$遞增排列，此即正規排序〉；最後一個鍵為主要鍵
    return {
        "persons": pd.DataFrame({"pid": np.arange(w.N), "age_band": w.g, "role": w.r, "out": w.o, "k_random": w.k}),
        "places": pd.DataFrame({"eid": np.arange(w.M), "type": w.s, "business": w.t, "capacity": w.C, "fixed_quota": w.Q}),
        "mirrors": pd.DataFrame({"pid": w.mi[o], "eid": w.me[o], "label": w.ml[o]}),
    }


@spec("D-14")
def decode(t):
    """解碼Φ⁻¹：三張資料表→網絡（條文見encode）。依序檢查五個條件，任一不符即拋出ValueError。"""
    # 條件一、二：〈欄位名稱與次序恰如上述〉；〈所有欄位為64位元帶號整數，且落於D-01所規定的值域〉
    if set(t) != set(COLUMNS):
        raise ValueError("必須恰有persons、places、mirrors三張表")
    for name, cols in COLUMNS.items():
        if list(t[name].columns) != list(cols):
            raise ValueError(f"{name}的欄位必須恰為{list(cols)}")
        for c, (lo, hi) in cols.items():
            x = t[name][c]
            if x.dtype != np.int64:                       # 其他寬度的整數也不接受，否則解碼後再編碼會與原表不同（T-14）
                raise ValueError(f"{name}.{c}必須為64位元帶號整數")
            if len(x) and ((lo is not None and x.min() < lo) or (hi is not None and x.max() > hi)):
                raise ValueError(f"{name}.{c}超出值域")
    P, E, M = t["persons"], t["places"], t["mirrors"]
    if (E["type"] == SITTER).any() or not E["business"].isin((NONE, *BUSINESS)).all():      # 〈`type`不得為7，因為sitter不是場所型別〉
        raise ValueError("places.type不得為居家托育，places.business須為營業別或-1")
    # 條件三：〈主鍵為自0起的連續整數〉
    if not (np.array_equal(P["pid"], np.arange(len(P))) and np.array_equal(E["eid"], np.arange(len(E)))):
        raise ValueError("主鍵必須為0起始的連續整數")
    # 條件四：〈$(pid,eid)$不重複且外鍵在範圍內〉
    if M.duplicated(["pid", "eid"]).any():
        raise ValueError("同一人與同一場所之間至多一個分身點")
    if len(M) and not (M["pid"].max() < len(P) and M["eid"].max() < len(E)):
        raise ValueError("外鍵超出範圍")
    # 條件五：正規排序，使同一網絡只有一種表示，Φ才是雙射（T-14）
    if not np.array_equal(np.lexsort((M["eid"], M["pid"])), np.arange(len(M))):
        raise ValueError("mirrors必須依(pid, eid)遞增排列")
    c = lambda s: s.to_numpy(np.int64)
    return World(c(P["age_band"]), c(P["role"]), c(P["out"]), c(P["k_random"]), c(E["type"]),
                 c(E["business"]), c(E["capacity"]), c(E["fixed_quota"]), c(M["pid"]), c(M["eid"]), c(M["label"]))
