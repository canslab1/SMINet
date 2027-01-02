r"""生成程序 G-01～G-13、抽樣算子 D-10～D-13 與前置條件 F-1～F-4。

本檔對應README第6節。生成程序𝒢(ϑ,N,ω)是確定性函數：參數ϑ、人口N與亂數種子相同，輸出必定逐元素相同。

閱讀次序：
    generate          對外的入口；先呼叫backbone，再呼叫g_attach
    ├ backbone        依表4第1至15列，逐一呼叫下列函式
      ├ g_ages              G-01  年齡與機構住民
      ├ g_students          G-04  就學、學制、住宿與安親補習班
      ├ g_households        G-02  家庭規模
      ├ g_homes             G-03  家庭成員
      ├ g_employment        G-05  就業與其餘角色
      ├ g_units             G-06  班級、寢室、照顧單元與其負責人
      ├ g_venues            G-09  開放場所
      ├ g_operators         G-13  保母、家庭商店與居家工作室的經營者
      ├ g_fieldworkers      G-07  業務員
      ├ g_fixed_count       G-08  在籍固定分身點數
      ├ g_departments       G-09  公司部門
      ├ g_premises          G-13  移入家庭的開放場所與部門
      ├ g_posts             G-09  職位
      ├ g_outing            G-10  當天是否外出
      └ g_random_count      G-11  造訪場所數與隨機分身點數
    └ g_attach        G-12  隨機分身點的偏好依附

共用的程式變數（各函式的「符號對照」不再重複）：
    p為參數ϑ；N為人口；seed為亂數種子；陣列的第i個元素屬於第i人或第e個場所，編號自0起。

在步驟之間傳遞的變數：每個變數只在產生它的函式說明一次，使用它的函式不再重複。以下依產生的次序列出。
    g_ages          g：年齡組；inst：機構住民的居住型別，其他人為-1
    g_students      stu：是否為學生；level：學制，非學生為-1；dorm：是否為住宿生；cram：是否參加安親班或補習班
    backbone        housed：是否住在家庭中，即既非住宿生也非機構住民
    g_households    size：各戶人數，其次序即家庭的編號
    g_homes         home：每人的家庭編號，不住在家庭者為-1
    g_employment    r：角色，就業者暫為-1；emp：是否為就業者；care：送托幼兒與日照長者的場所型別，其他人為-1
    g_units         kind、count：各單元的型別與在籍成員數；at：每人在標籤0、1、2的單元編號，沒有者為-1；
                    te、cg：導師、照顧與補教人員的編號；sit：送居家托育的幼兒所屬的保母家序號；wards：各保母家的受托幼兒數
    g_venues        vs、vC、vQ：開放場所的型別、容量與職位數
    g_operators     nanny、keeper、maker：保母、家庭商店經營者與居家工作室經營者的編號
    g_fieldworkers  r：全部確定的角色
    g_fixed_count   f：在籍固定分身點數；backbone在g_outing之後改為當天的固定分身點數
    g_departments   team：各部門的規模
    g_premises      moved：移入家庭的開放場所與部門，在「全部開放場所、全部部門」這個排列中的位置
    g_posts         posts：在籍的職位，即[(人, 職場的位置, 標籤)]
    g_outing        o：當天是否外出
    g_random_count  k：隨機分身點的目標數
    generate        w：backbone回傳的網絡，只含固定分身點；g_attach據此加入隨機分身點
"""
from __future__ import annotations
import math
from fractions import Fraction
import numpy as np
from .registry import spec
from .params import (CH, ST, TE, WK, FW, HM, EL, SE, NU, DC, IN, CG, OW, NR, HOME, DORM, LTC, JAIL, CLASS, CRAM, NURSERY, SITTER, DAYCARE,
                     DEPT, OPEN, UNITS, BUSINESS, NONE, ADULT, ELDER, validate)
from .structure import World, dec, kmax, place_count, public_count, public_type


class Infeasible(Exception):
    r"""前置條件F-1～F-4不成立。

    ┌─ 規範 前置條件
    │ 生成程序有四個前置條件，任一條不成立即回報不可行，不做靜默修補，並依下列次序檢查：F-1，住在家
    ┊ 庭中的20–64歲人口足以填滿其餘單人戶；F-2，剩餘住在家庭中的成年人不少於多人戶數；F-3，可擔任負
    ┊ 責人的人口，即年齡組屬於$`\Gamma(\text{TE})`$的就業者，不少於班級與$`\mathcal{U}`$類單元的總
    ┊ 數；F-4，家中沒有送居家托育幼兒的候選經營者，不少於居家托育的單元數$`K_{\text{N}}`$。F-1與F-2
    ┊ 在表4的第4列檢查，F-3在第6列，F-4在第8列。人口太少時較容易不可行：在預設參數下，人口為1、10與
    ┊ 20時，分別約有38%、10%與2%的種子不可行，人口為50與100時，各4,000個種子中都沒有出現。遇到不可行
    ┊ 時，應更換種子或增加人口。
    └─

    F-1與F-2在g_homes檢查，F-3在g_units檢查，F-4在g_operators檢查。
    """


def stream(seed, step):
    r"""第step條均勻亂數流；連續呼叫.random()即依序取得該流的亂數。

    ┌─ 規範 亂數約定
    │ 「依$`u`$排序」指由小到大排列，相同時以編號小者優先，等價於均勻隨機排列。要讓不同程式產生逐元
    ┊ 素相同的網絡，除了公式之外還必須約定亂數的配置與列舉次序，約定如下。
    │
    │ 1. 亂數流：第$`t`$條流由NumPy（檢測版本2.1.3與2.5.5）的`default_rng([seed, t])`以`random()`依
    ┊ 序產生雙精度亂數。$`1`$至$`8`$號流對應G-01至G-08；$`9,10,11`$號流依序為G-09的開放場所、部門與
    ┊ 職位指派；$`12,13`$號流對應G-11與G-12；$`14`$號流對應G-10；$`15,16,17`$號流依序為G-13的經營
    ┊ 者、家庭商店與居家工作室。
    │ 2. 子流：上標的a、b、c、d是同一條流的連續區段，先取完全部a，再取b，依此類推。G-01、G-03、
    ┊ G-04、G-05、G-06的每一區段各$`N`$個，G-07、G-08、G-10與G-11的亂數流各$`N`$個，G-09的9a與9b各
    ┊ $`\lceil\nu N\rceil`$個，G-13的15號流$`N`$個、16號流$`\lceil\nu N\rceil`$個、17號流每個部門1
    ┊ 個，G-12的13a與13b各$`\sum_ik_i`$個。
    │ 3. 亂數的索引：未指明時$`u_i`$屬於第$`i`$人；9a、9b與16號流依開放場所的產生次序，17號流依部門
    ┊ 的產生次序；13a與13b依造訪$`(i,j)`$的字典序編號，與後來的處理次序無關；第2、10、11條流依抽取次
    ┊ 序使用。
    │ 4. 場所編號：依序為家庭（抽取次序）、寢室與各單元（依dorm、ltc、jail、class、cram、nursery、
    ┊ daycare的次序；class與cram再依學制幼、小、中、高、大專，同組內依單元編號）、開放場所、部門（產
    ┊ 生次序）。移入家庭的開放場所與部門不另成為場所，其餘者依原次序接續編號。D-10的索引$`j`$自0起，
    ┊ 候選者依編號遞增排列；取值自$`m_1`$起的分布，其值為$`m_1+\text{Inv}`$。
    │ 5. 入住與編組：排序後第$`x`$位依次對應編號第$`x`$小的單人戶或多人戶；其餘席位依家庭編號遞增逐
    ┊ 戶填滿，填滿一戶再填下一戶。每一組的成員排序後第$`x`$位（自0起）編入該組第$`x\bmod m_t`$個單
    ┊ 元。負責人排序後，前面的人依場所編號逐一任教全部班級，其後的人再依場所編號逐一負責全部
    ┊ $`\mathcal{U}`$類單元。
    │ 6. 職位指派的三個批次內，均依人的編號遞增處理，第二批次不區分WK與FW。抽取職位時，候選者依全部
    ┊ 開放場所與部門的產生次序排列，移入家庭者仍占原來的位置。
    │ 7. 取整：$`\lceil\nu N\rceil`$、$`\lceil\rho C_e\rceil`$、$`\lceil n_t/c_t\rceil`$、
    ┊ $`\lfloor\chi N_{65+}+\tfrac12\rfloor`$、$`\lfloor\eta\lceil\nu N\rceil+\tfrac12\rfloor`$、
    ┊ $`\lfloor\nu_{\text{W}}N+\tfrac12\rfloor`$、D-05的$`k^{\max}`$與$`\varepsilon N`$的比較，一律
    ┊ 以參數的十進位值（能還原該雙精度數的最短十進位表示）做精確有理數運算，避免浮點誤差改變取整結
    ┊ 果；例如業務員的$`(1-0.02\times16)/0.02`$應為34，雙精度運算卻得33。其餘運算一律採雙精度浮點
    ┊ 數；以整數給定的參數須先轉為浮點數，不得以定長整數計算，否則
    ┊ $`(n^{\text{B}}_e+\delta)^{\gamma}`$等次方可能溢位而得到錯誤的機率。
    └─

    各項約定在程式中的位置：
        第1項  本函式，以及各步驟傳入的step
        第2項  random((m, N))：第0列即a段，第1列即b段，其餘類推
        第3項  各步驟以人、場所或造訪的編號作為亂數的索引
        第4項  backbone中s、t、C、Q的串接次序與place；inv回傳的索引自0起
        第5項  g_homes與g_units
        第6項  g_posts的order，以及傳入g_posts的s與left的排列
        第7項  dec與kmax；g_attach的float
    """
    return np.random.default_rng([seed, step])


# ==================== 第6.1節 抽樣算子 ====================
@spec("D-10")
def inv(w, u):
    r"""反函數抽樣：將均勻亂數u轉為依權重w分布的索引。u可為純量或陣列。

    ┌─ 規範 D-10
    │ **反函數抽樣。** $`\text{Inv}(w,u)=\min\{j:\sum_{x\le j}w_x>u\sum_x w_x\}`$。權重不必正規化；
    ┊ 實作時計算未正規化權重的雙精度累積和，以其最後一項為總和，並直接與$`u`$乘總和比較。若乘積因捨
    ┊ 入而等於總和，則取最後一個權重為正的索引；總和不是正的有限值時，回報錯誤。
    └─

    符號對照：
        w ↔ $w_x$：權重；為0者不可能被選中
        c：累積和，c[j]即前j+1項權重之和，c[-1]即總和
    """
    w = np.asarray(w, dtype=float)
    c = np.cumsum(w)                                      # 〈計算未正規化權重的雙精度累積和，以其最後一項為總和〉
    if not 0 < c[-1] < math.inf:                          # 〈總和不是正的有限值時，回報錯誤〉
        raise ValueError("權重總和必須為正的有限值")
    j = np.searchsorted(c, np.asarray(u) * c[-1], side="right")      # 第一個滿足c[j]>u·總和的j；side="right"對應嚴格大於
    return np.minimum(j, np.flatnonzero(w)[-1])           # 〈若乘積因捨入而等於總和，則取最後一個權重為正的索引〉


@spec("D-11")
def pl_weights(expo, lo, hi):
    r"""離散截斷冪次律未正規化的權重；索引0對應取值lo。供inv抽樣使用（D-10）。

    ┌─ 規範 D-11
    │ **離散截斷冪次律。** $`\text{PL}(\alpha;m_1,m_2)`$的機率為
    ┊ $`\Pr(K=x)=x^{-\alpha}\big/\sum_{y=m_1}^{m_2}y^{-\alpha}`$，$`x\in\{m_1,\dots,m_2\}`$。
    └─

    符號對照：
        expo ↔ $\alpha$：冪次指數
        lo ↔ $m_1$：取值下界
        hi ↔ $m_2$：取值上界，即cut-off
    """
    return np.arange(lo, hi + 1, dtype=float) ** (-expo)  # 〈$x\in\{m_1,\dots,m_2\}$〉


@spec("D-11")
def pl_pmf(expo, lo, hi):
    """離散截斷冪次律的機率向量（條文見pl_weights）；供檢定與圖表使用。"""
    x = pl_weights(expo, lo, hi)
    return x / x.sum()                                    # 〈$\Pr(K=x)=x^{-\alpha}\big/\sum_{y=m_1}^{m_2}y^{-\alpha}$〉


@spec("D-12")
def dtn_weights(mu, sd, lo, hi):
    r"""離散化截斷常態未正規化的權重；索引0對應取值lo。供inv抽樣使用（D-10）。

    ┌─ 規範 D-12
    │ **離散化截斷常態。** $`\text{DTN}(\mu,\sigma;\ell,h)`$的機率正比於
    ┊ $`\Phi\bigl(\tfrac{x+1/2-\mu}{\sigma}\bigr)-\Phi\bigl(\tfrac{x-1/2-\mu}{\sigma}\bigr)`$，
    ┊ $`x\in\{\ell,\dots,h\}`$；$`\sigma=0`$時為$`[x=\mu]`$。其中
    ┊ $`\Phi(z)=\tfrac12\,\text{erfc}(-z/\sqrt2)`$為標準常態的累積分布函數。
    └─

    符號對照：
        mu ↔ $\mu$：平均參數
        sd ↔ $\sigma$：標準差參數
        lo ↔ $\ell$：取值下界
        hi ↔ $h$：取值上界
        F ↔ $\Phi$：以x為引數的常態累積分布函數，即Φ((x-μ)/σ)
    """
    ks = np.arange(lo, hi + 1)                            # 〈$x\in\{\ell,\dots,h\}$〉
    if sd == 0:
        return (ks == mu).astype(float)                   # 〈$\sigma=0$時為$[x=\mu]$〉
    F = lambda x: 0.5 * math.erfc(-(x - mu) / (sd * math.sqrt(2)))      # 〈$\Phi(z)=\tfrac12\,\text{erfc}(-z/\sqrt2)$〉，z=(x-mu)/sd
    return np.array([F(k + 0.5) - F(k - 0.5) for k in ks])      # 整數k吸收區間[k-1/2, k+1/2]內的常態機率


@spec("D-12")
def dtn_pmf(mu, sd, lo, hi):
    """離散化截斷常態的機率向量（條文見dtn_weights）；供檢定、估計與圖表使用。"""
    x = dtn_weights(mu, sd, lo, hi)
    return x / x.sum()


@spec("D-13")
def team_weights(p):
    r"""部門規模未正規化的權重；索引0對應規模1。供inv抽樣使用（D-10）。

    ┌─ 規範 D-13
    │ **部門規模分布。** 人力資源統計月報的表21（DGBAS, 2026）統計的是「就業者所在職場的規模」，大型
    ┊ 職場因而被重複計入。令$`q^{\text{team}}_c`$為級距$`I_c`$的就業人數，$`\bar m_c`$為級距中點。假
    ┊ 設同一級距內各種規模的部門數相同，則以場所為單位的規模分布為
    │
    │ ```math
    │ \Pr(X=x)\propto\frac{q^{\text{team}}_c}{\bar m_c\,|I_c|},\qquad x\in I_c.
    │ ```
    └─

    符號對照：
        w ↔ $q^{\text{team}}_c$：級距內的就業人數
        x ↔ $\Pr(X=x)$：各規模的權重，與機率成正比
    """
    x = np.zeros(p.team_rng[-1][1])
    for w, (lo, hi) in zip(p.team_w, p.team_rng):         # 級距I_c＝{lo,…,hi}
        x[lo - 1:hi] = w / ((lo + hi) / 2) / (hi - lo + 1)      # 除以級距中點即反轉規模偏誤；再除以|I_c|平均分給級距內各規模
    return x


@spec("D-13")
def team_pmf(p):
    """部門規模的機率向量（條文見team_weights）；供檢定使用。"""
    x = team_weights(p)
    return x / x.sum()


# ==================== 第6.2節 生成步驟 ====================
@spec("G-01")
def g_ages(p, N, seed):
    r"""抽取每人的年齡組，並決定誰是機構住民。

    ┌─ 規範 G-01
    │ **年齡與機構住民。** $`g_i=\text{Inv}(q^{\text{age}},u^{(1a)}_i)`$。若
    ┊ $`u^{(1b)}_i<p^{\text{ltc}}_{g_i}`$則住在長照機構；若
    ┊ $`p^{\text{ltc}}_{g_i}\le u^{(1b)}_i<p^{\text{ltc}}_{g_i}+p^{\text{jail}}_{g_i}`$則住在矯正機
    ┊ 關。兩者合稱機構住民，$`r_i=\text{IN}`$。
    └─

    符號對照：
        u ↔ $u^{(1a)}_i$：第0列；第1列為$u^{(1b)}_i$
        inst：機構住民的居住型別（LTC或JAIL），其他人為-1
    回傳(g, inst)；g為長度N的年齡組索引0～13。
    """
    u = stream(seed, 1).random((2, N))
    g = inv(p.age_w, u[0])                                # 〈$g_i=\text{Inv}(q^{\text{age}},u^{(1a)}_i)$〉
    a, b = np.array(p.ltc_p)[g], np.array(p.jail_p)[g]
    inst = np.where(u[1] < a, LTC, np.where(u[1] < a + b, JAIL, -1))      # 〈若$u^{(1b)}_i<p^{\text{ltc}}_{g_i}$則住在長照機構；若$p^{\text{ltc}}_{g_i}\le u^{(1b)}_i<p^{\text{ltc}}_{g_i}+p^{\text{jail}}_{g_i}$則住在矯正機關〉
    return g, inst


@spec("G-02")
def g_households(p, n, seed):
    r"""抽取各戶人數，總和恰為n。

    ┌─ 規範 G-02
    │ **家庭規模。** 令$`N_{\text{H}}`$為住在家庭中的人數，即扣除住宿生（G-04）與機構住民（G-01）之
    ┊ 後的人數。依序抽取$`X_h=1+\text{Inv}(q^{\text{hh}},u^{(2)}_h)`$，直到累計人數首次達到
    ┊ $`N_{\text{H}}`$，最後一戶截尾，使總和恰為$`N_{\text{H}}`$。此後家庭規模一律指截尾後的實際人
    ┊ 數。$`N_{\text{H}}=0`$時沒有任何家庭。沒有營業的家庭，容量與名額都等於家庭規模，即
    ┊ $`C_e=Q_e=X_h`$；營業家庭的容量與名額見G-13。
    └─

    符號對照：
        n ↔ $N_{\text{H}}$：住在家庭中的人數
        size ↔ $X_h$：各戶規模，依抽取次序排列；此次序也是家庭的編號
    回傳size。每戶至少1人，因此至多n戶就會達到n；一次取n個亂數與逐一抽取的結果相同。
    """
    if n == 0:
        return np.zeros(0, dtype=int)                     # 〈$N_{\text{H}}=0$時沒有任何家庭〉
    size = 1 + inv(p.hh_w, stream(seed, 2).random(n))     # 〈依序抽取$X_h=1+\text{Inv}(q^{\text{hh}},u^{(2)}_h)$〉
    c = np.cumsum(size)
    m = int(np.searchsorted(c, n))                        # 〈直到累計人數首次達到$N_{\text{H}}$〉：第一個使c[m]>=n的戶
    size = size[:m + 1].copy()
    size[m] -= c[m] - n                                   # 〈最後一戶截尾，使總和恰為$N_{\text{H}}$〉
    return size


@spec("G-03")
def g_homes(p, g, housed, size, seed):
    r"""將每個住在家庭中的人分配到一戶。

    ┌─ 規範 G-03
    │ **家庭成員。** 使用三組彼此獨立的亂數$`u^{(3a)},u^{(3b)},u^{(3c)}`$，以下只分配住在家庭中的
    ┊ 人。首先，單人戶（截尾後規模為1者）共$`n_1`$戶，將住在家庭中的65歲以上者（共$`n_{\text{old}}`$
    ┊ 人）依$`u^{(3a)}`$排序，取前
    ┊ $`n_{\text{SE}}=\min\{\lfloor\chi N_{65+}+\tfrac12\rfloor,n_1,n_{\text{old}}\}`$人，依序入住編
    ┊ 號最小的$`n_{\text{SE}}`$個單人戶，其中$`N_{65+}`$為65歲以上的總人數，含機構住民；其餘單人戶由
    ┊ 住在家庭中的20–64歲者依$`u^{(3a)}`$排序後依序遞補，兩群不合併重排。其次，剩餘的成年人依
    ┊ $`u^{(3b)}`$排序，每一個多人戶先分配一名成年人。最後，其餘的人依$`u^{(3c)}`$排序，填滿剩餘席
    ┊ 位。第二、三步若重複使用$`u^{(3a)}`$，已被選走的長者會使剩餘排序產生年齡偏誤，因此三組亂數必須
    ┊ 獨立。
    └─

    符號對照：
        u ↔ $u^{(3a)},u^{(3b)},u^{(3c)}$：第0、1、2列
        n_se ↔ $n_{\text{SE}}$：入住單人戶的長者人數
        solo ↔ $n_1$：單人戶的編號，個數為n_1
        multi：多人戶的編號
        by(row, mask)：在mask內的人，依第row列亂數排序後的編號
        housed：是否住在家庭中，即既非住宿生也非機構住民
    回傳home：home[i]為第i人的家庭編號，不住在家庭者為-1。
    """
    N = len(g)
    u = stream(seed, 3).random((3, N))                    # 〈使用三組彼此獨立的亂數$u^{(3a)},u^{(3b)},u^{(3c)}$〉
    home = np.full(N, -1)                                 # -1表示尚未入住
    solo, multi = np.flatnonzero(size == 1), np.flatnonzero(size > 1)      # 〈單人戶（截尾後規模為1者）共$n_1$戶〉

    def by(row, mask):
        x = np.flatnonzero(mask)
        return x[np.argsort(u[row, x], kind="stable")]    # 穩定排序：亂數相同時編號小者優先

    # 第一步：單人戶。長者在前、20–64歲者在後，兩群不合併重排
    elders = by(0, housed & (g == ELDER))                 # 〈將住在家庭中的65歲以上者（共$n_{\text{old}}$人）依$u^{(3a)}$排序〉
    n_se = min(math.floor(dec(p.solo_elder) * int((g == ELDER).sum()) + Fraction(1, 2)), len(solo), len(elders))      # 〈$n_{\text{SE}}=\min\{\lfloor\chi N_{65+}+\tfrac12\rfloor,n_1,n_{\text{old}}\}$〉
    prime = by(0, housed & (g >= ADULT) & (g < ELDER))
    if len(prime) < len(solo) - n_se:
        raise Infeasible("F-1：住在家庭中的20至64歲人口不足以填滿其餘單人戶")
    home[elders[:n_se]] = solo[:n_se]                     # 〈依序入住編號最小的$n_{\text{SE}}$個單人戶〉
    home[prime[:len(solo) - n_se]] = solo[n_se:]          # 〈其餘單人戶由住在家庭中的20–64歲者依$u^{(3a)}$排序後依序遞補〉

    # 第二步：每一個多人戶先有一名成年人，保證A-12
    heads = by(1, housed & (g >= ADULT) & (home < 0))     # 〈剩餘的成年人依$u^{(3b)}$排序〉
    if len(heads) < len(multi):
        raise Infeasible("F-2：住在家庭中的成年人不足以使每戶至少一名成年人")
    home[heads[:len(multi)]] = multi                      # 〈每一個多人戶先分配一名成年人〉

    # 第三步：填滿其餘席位。席位數＝Σ(size-1)，恰等於尚未入住的人數，保證A-11
    rest = by(2, housed & (home < 0))                     # 〈其餘的人依$u^{(3c)}$排序〉
    home[rest] = np.repeat(multi, size[multi] - 1)        # 〈填滿剩餘席位〉：逐戶填滿
    return home


@spec("G-04")
def g_students(p, g, inst, seed):
    r"""決定誰是學生、其學制、是否住宿，以及是否參加安親班或補習班。

    ┌─ 規範 G-04
    │ **就學、住宿與安親補習班。** 非機構住民若$`u^{(4a)}_i<p^{\text{stu}}_{g_i}`$，則
    ┊ $`r_i=\text{ST}`$，學制$`L`$為$`\text{Inv}(q^{\text{lev}}_{g_i},u^{(4b)}_i)`$。大專學生若
    ┊ $`u^{(4c)}_i<p^{\text{dorm}}`$則為住宿生。令$`x_i`$表示學生是否參加安親班或補習班，即是否有第
    ┊ 二固定分身點：$`x_i=[u^{(4d)}_i<p^{\text{cram}}_L]`$，非學生的$`x_i=0`$。由於
    ┊ $`p^{\text{cram}}_{\text{U}}=0`$（V-03），住宿生的$`x_i`$恆為0。
    └─

    符號對照：
        u：第0至3列依序為$u^{(4a)}$、$u^{(4b)}$、$u^{(4c)}$、$u^{(4d)}$
        stu：是否為學生；為真者r_i＝ST
        level：學制索引0～4（幼、小、中、高、大專），非學生為-1
        dorm：是否為住宿生
        cram ↔ $x_i$：是否參加安親班或補習班，即是否有第二固定分身點
    回傳(stu, level, dorm, cram)。
    """
    u = stream(seed, 4).random((4, len(g)))
    stu = (inst < 0) & (u[0] < np.array(p.stu_p)[g])      # 〈非機構住民若$u^{(4a)}_i<p^{\text{stu}}_{g_i}$〉
    level = np.full(len(g), -1)
    for a in np.unique(g[stu]):                           # 同一年齡組的學生共用同一組學制權重，可一次抽取
        x = np.flatnonzero(stu & (g == a))
        level[x] = inv(p.level_w[a], u[1, x])             # 〈$\text{Inv}(q^{\text{lev}}_{g_i},u^{(4b)}_i)$〉
    dorm = (level == 4) & (u[2] < p.dorm_p)               # 〈大專學生若$u^{(4c)}_i<p^{\text{dorm}}$則為住宿生〉
    cram = stu & (u[3] < np.array(p.cram_p)[level])       # 〈$x_i=[u^{(4d)}_i<p^{\text{cram}}_L]$〉；大專的機率為0，故住宿生的x_i恆為0
    return stu, level, dorm, cram


@spec("G-05")
def g_employment(p, g, inst, home, size, stu, seed):
    r"""未就學者分為就業者與未就業者；未就業者的角色，以及幼兒與長者的白天去處在此確定。

    ┌─ 規範 G-05
    │ **就業與其餘角色。** 其餘的人若$`u^{(5a)}_i<p^{\text{emp}}_{g_i}`$則為就業者。未就業者依年齡、
    ┊ 家庭規模與白天去處決定角色。年齡組0者，$`u^{(5b)}_i<p^{\text{nur}}`$者送托嬰中心，
    ┊ $`p^{\text{nur}}\le u^{(5b)}_i<p^{\text{nur}}+p^{\text{sit}}`$者送居家托育，兩者皆為NU，其餘為
    ┊ CH。其餘未滿65歲者為HM（年齡組3至12；由V-03，年齡組1與2必為學生）。長者為SE（65歲以上且單人
    ┊ 戶）；非單人戶的長者中，$`u^{(5b)}_i<p^{\text{day}}`$者為DC，其餘為EL。角色SE因此專指未就業的
    ┊ 獨居老人；65歲以上獨居而仍在工作者，角色為上班族、業務員或自家經營者，前兩者可以有根以外的固定
    ┊ 分身點。
    └─

    符號對照：
        u ↔ $u^{(5a)}_i$：第0列；第1列為$u^{(5b)}_i$
        emp：是否為就業者；其角色留待G-06、G-13與G-07決定
        care：送托幼兒與日照長者的場所型別（NURSERY、SITTER、DAYCARE），其他人為-1
        r ↔ $r_i$：角色；此時就業者仍為-1
    回傳(r, emp, care)。機構住民、就學、就業與其餘四者互斥且窮盡，其餘者又依年齡組、家庭規模與白天去處
    互斥且窮盡，故每人恰有一個角色。
    """
    u = stream(seed, 5).random((2, len(g)))
    r = np.full(len(g), -1)
    r[inst >= 0] = IN                                     # 承接G-01
    r[stu] = ST                                           # 承接G-04
    emp = (r < 0) & (u[0] < np.array(p.emp_p)[g])         # 〈其餘的人若$u^{(5a)}_i<p^{\text{emp}}_{g_i}$則為就業者〉
    rest = (r < 0) & ~emp                                 # 〈未就業者依年齡、家庭規模與白天去處〉
    alone = np.r_[size, 0][home] == 1                     # 是否住在單人戶；home為-1者（住宿生與機構住民）對應末尾補上的0，恆為假
    care = np.full(len(g), -1)
    kid, old = rest & (g == 0), rest & (g == ELDER) & ~alone
    care[kid & (u[1] < p.nursery_p + p.sitter_p)] = SITTER      # 先把較寬的區間全部標為居家托育，下一行再把其中屬於托嬰中心的一段改回來
    care[kid & (u[1] < p.nursery_p)] = NURSERY            # 〈$u^{(5b)}_i<p^{\text{nur}}$者送托嬰中心，$p^{\text{nur}}\le u^{(5b)}_i<p^{\text{nur}}+p^{\text{sit}}$者送居家托育〉
    care[old & (u[1] < p.daycare_p)] = DAYCARE            # 〈$u^{(5b)}_i<p^{\text{day}}$者為DC〉
    r[kid] = np.where(care[kid] >= 0, NU, CH)
    r[rest & (g > 0) & (g < ELDER)] = HM                  # 〈HM（年齡組3至12；由V-03，年齡組1與2必為學生）〉
    r[rest & (g == ELDER) & alone] = SE                   # 〈SE（65歲以上且單人戶）〉
    r[old] = np.where(care[old] >= 0, DC, EL)
    return r, emp, care


@spec("G-06")
def g_units(p, g, inst, level, dorm, cram, care, emp, seed):
    r"""將學生、住宿生、機構住民與受照顧者編成班級、寢室與照顧單元，並選出每個單元的負責人。

    ┌─ 規範 G-06
    │ **班級、寢室與照顧單元。** 下列各組依序編組：住宿生（dorm）、住在長照機構者（ltc）、收容於矯正
    ┊ 機關者（jail）、各學制的學生（class）、各學制中$`x_i=1`$的學生（cram），以及送托嬰中心（
    ┊ nursery）與日照中心（daycare）者，最後是送居家托育（sitter）者。安親補習班依學制分別編班。某一
    ┊ 組有$`n_t>0`$名成員時，設$`m_t=\lceil n_t/c_t\rceil`$個單元，其中$`c_t`$為該組設定的平均人數，
    ┊ 班級為$`c_L`$，其餘為$`c_u`$。由於單元數無條件進位，實際的平均人數不超過$`c_t`$，該組人數愈多
    ┊ 則愈接近。成員依亂數（班級為$`u^{(6a)}`$，其餘為$`u^{(6c)}`$）排序後輪流編入，因此同組各單元的
    ┊ 人數至多相差1。居家托育的單元不另設場所，也不選負責人，其第$`x`$個單元設在G-13選出的第$`x`$名
    ┊ 保母家中，單元數記為$`K_{\text{N}}`$，沒有送居家托育者時$`K_{\text{N}}=0`$。負責人由年齡組屬於
    ┊ $`\Gamma(\text{TE})`$的就業者依$`u^{(6b)}`$排序後選出：先為每一個班級取一名導師，
    ┊ $`r_i=\text{TE}`$；再為每一個$`\mathcal{U}`$類單元取一名照顧與補教人員，$`r_i=\text{CG}`$。宿
    ┊ 舍寢室沒有負責人。單元的$`Q_e=C_e`$為在籍成員數，有負責人者再加1，與當天是否外出無關。住宿生與
    ┊ 機構住民以寢室或舍房為根分身點，其餘的人以家庭為根分身點；班級、托嬰中心、保母家與日照中心為第
    ┊ 一固定分身點，安親補習班為第二固定分身點，負責人則以第一固定分身點連結其負責的單元。
    └─

    符號對照：
        c ↔ $c_t$：平均每單元人數
        x ↔ $n_t$：某一組的成員，個數為n_t
        m ↔ $m_t$：該組的單元數
        kind、count：各單元的型別與在籍成員數（不含負責人）
        at：at[a][i]為第i人標籤a的單元編號，沒有者為-1；at[0]為宿舍、長照與矯正機關，at[1]為班級與照顧單元（負責人則為其負責的單元，可以是長照、矯正機關或安親補習班的單元），at[2]為安親補習班
        lead：負責人的編號，依單元次序排列；前面是各班導師，其後是其他單元的照顧與補教人員
        sit：送居家托育的幼兒所屬的保母家序號，自0起，其他人為-1
        wards：各保母家的受托幼兒數，個數為$K_{\text{N}}$
    回傳(kind, count, at, te, cg, sit, wards)；te與cg為擔任導師與照顧、補教人員者的編號。
    """
    N = len(g)
    u = stream(seed, 6).random((3, N))                    # 第0、1、2列為u^(6a)、u^(6b)、u^(6c)
    size = dict(zip(UNITS, p.unit_size))
    # 各組依場所編號的次序排列：(型別, 標籤, 成員, 設定的平均人數)
    groups = [(DORM, 0, dorm, size[DORM]), (LTC, 0, inst == LTC, size[LTC]), (JAIL, 0, inst == JAIL, size[JAIL])]
    groups += [(CLASS, 1, level == L, c) for L, c in enumerate(p.class_size)]
    groups += [(CRAM, 2, cram & (level == L), size[CRAM]) for L in range(5)]      # 〈安親補習班依學制分別編班〉
    groups += [(t, 1, care == t, size[t]) for t in (NURSERY, DAYCARE, SITTER)]      # 〈最後是送居家托育（sitter）者〉
    kind, count, at = [], [], np.full((3, N), -1)
    sit, wards = np.full(N, -1), np.zeros(0, dtype=int)   # 〈沒有送居家托育者時$K_{\text{N}}=0$〉
    for t, a, mask, c in groups:
        x = np.flatnonzero(mask)
        if not len(x):
            continue                                      # 〈某一組有$n_t>0$名成員時〉才設單元
        m = math.ceil(len(x) / dec(c))                    # 〈$m_t=\lceil n_t/c_t\rceil$個單元〉
        x = x[np.argsort(u[0 if t == CLASS else 2, x], kind="stable")]      # 〈成員依亂數（班級為$u^{(6a)}$，其餘為$u^{(6c)}$）排序後輪流編入〉
        turn = np.arange(len(x)) % m                      # 第x位（自0起）編入第x mod m_t個單元
        if t == SITTER:                                   # 〈居家托育的單元不另設場所，也不選負責人〉
            sit[x], wards = turn, np.bincount(turn, minlength=m)
            continue
        at[a, x] = len(kind) + turn                       # len(kind)為先前各組已用掉的單元數
        kind += [t] * m
        count += np.bincount(turn, minlength=m).tolist()
    kind, count = np.array(kind, dtype=int), np.array(count, dtype=int)
    # 負責人：先各班導師，再其他須有人負責的單元；兩者由同一批依序選出
    rooms = np.flatnonzero(kind == CLASS)
    others = np.flatnonzero((kind != CLASS) & (kind != DORM))
    pool = np.flatnonzero(emp & np.isin(g, p.role_bands(TE)))      # 〈年齡組屬於$\Gamma(\text{TE})$的就業者〉
    if len(pool) < len(rooms) + len(others):
        raise Infeasible("F-3：可擔任負責人的人口少於班級與照顧單元數")
    lead = pool[np.argsort(u[1, pool], kind="stable")][:len(rooms) + len(others)]      # 〈依$u^{(6b)}$排序〉
    at[1, lead] = np.r_[rooms, others]                    # 負責人以第一固定分身點連結所負責的單元
    return kind, count, at, lead[:len(rooms)], lead[len(rooms):], sit, wards


@spec("G-07")
def g_fieldworkers(p, r, emp, te, cg, ow, seed):
    r"""確定就業者的角色；完成後每人的角色都已確定。

    ┌─ 規範 G-07
    │ **業務員。** 不屬於TE、CG與OW的就業者，若$`u^{(7)}_i<\phi`$則為FW，否則為WK。$`\phi`$以這群人
    ┊ 為母數，因此業務員占全部就業者的比率略低於$`\phi`$，在預設參數下約為4.7%。
    └─

    符號對照：
        fw ↔ $u^{(7)}_i<\phi$：抽中業務員與否
        r ↔ $r_i$：角色
        te、cg、ow：導師、照顧與補教人員、自家經營者的編號
    回傳新的r，不改動傳入的陣列。
    """
    fw = stream(seed, 7).random(len(r)) < p.fw_share
    r = r.copy()
    r[emp] = np.where(fw[emp], FW, WK)                    # 〈若$u^{(7)}_i<\phi$則為FW，否則為WK〉
    r[te], r[cg], r[ow] = TE, CG, OW                      # 抽籤只適用於〈不屬於TE、CG與OW的就業者〉，故最後覆寫
    return r


@spec("G-08")
def g_fixed_count(p, r, cram, seed):
    r"""抽取每人的在籍固定分身點數（含根分身點），與當天是否外出無關。

    ┌─ 規範 G-08
    │ **在籍固定分身點數。** 
    ┊ $`f^\ast_i=\ell_{r_i}+\text{Inv}\bigl(\text{DTN}(\mu_{r_i},\sigma_{r_i};\ell_{r_i},h_{r_i}),u^{(8)}_i\bigr)+x_i`$。
    ┊ 平均數完全由角色與學生的$`x_i`$（G-04）決定，且每增加一個分身點都必須有表2所列的真實場所型別與
    ┊ 之對應。
    └─

    符號對照：
        f ↔ $f^\ast_i$：在籍固定分身點數；迴圈內尚未計入x_i，回傳時才加上
        cram ↔ $x_i$：學生是否參加安親班或補習班；其他角色恆為假
    回傳f + cram。同一角色的分布相同，因此逐角色一次抽取。
    """
    u = stream(seed, 8).random(len(r))
    f = np.empty(len(r), dtype=int)
    for a in range(NR):
        x = r == a
        f[x] = p.f_lo[a] + inv(dtn_weights(p.mu[a], p.sd[a], p.f_lo[a], p.f_hi[a]), u[x])      # 〈$f^\ast_i=\ell_{r_i}+\text{Inv}\bigl(\text{DTN}(\mu_{r_i},\sigma_{r_i};\ell_{r_i},h_{r_i}),u^{(8)}_i\bigr)+x_i$〉
    return f + cram                                       # 加上x_i，至此才是完整的在籍固定分身點數


@spec("G-09")
def g_venues(p, N, seed):
    r"""建立開放場所，包含稍後移入家庭者。

    ┌─ 規範 G-09
    │ **工作場所與職位。** 開放場所共$`\lceil\nu N\rceil`$個，容量
    ┊ $`C_e\sim\text{PL}(\beta;c_{\min},c_{\max})`$（亂數$`u^{(9a)}`$），型別依
    ┊ $`q^{\text{type}}_s[C_e\in J_s]`$抽取（亂數$`u^{(9b)}`$），因此全體開放場所的容量恰為單一冪次
    ┊ 律。$`q^{\text{type}}`$只在容量符合的型別之間比較，不是最終的數量比；例如百貨商場的權重占
    ┊ 4.1%，但只能設在容量200以上的場所，在預設參數下實際約占0.6%。職位數
    ┊ $`Q_e=\min\{C_e,\bar Q,\max(1,\lceil\rho C_e\rceil)\}`$。開放場所先於G-13產生，部門則在G-08之
    ┊ 後產生。令$`D_{\text{TE}}`$為$`f^\ast_i=3`$的教師人數，即其所需的部門職位數；
    ┊ $`D=D_{\text{TE}}+\sum_{r_i\in\{\text{WK},\text{FW}\}}(f^\ast_i-1)+K_{\text{S}}+K_{\text{W}}`$
    ┊ 為全部所需職位數，已包含$`D_{\text{TE}}`$，以及家庭商店與居家工作室的經營者各占的1個職位（
    ┊ G-13），但不含班級與各單元的席位；部門依D-13逐一產生，每個部門以一次Inv由規模1至
    ┊ $`\max_c\max I_c`$（預設為29）抽出（亂數流10），每次抽取之前先檢查，直到職位不超過
    ┊ $`\bar Q_{\text{H}}`$的部門至少有$`K_{\text{W}}`$個，且同時滿足
    │
    │ ```math
    │ \sum_{e\in\text{dept}}Q_e\ge D_{\text{TE}}+K_{\text{W}}+\bar Q+\bar Q_{\text{H}}\quad\text{且
    ┊ }\quad\sum_{e\in\text{work}}Q_e\ge D+\bar Q+\bar Q_{\text{H}} .
    │ ```
    │
    │ 兩式的加總範圍是所產生的全部部門，以及全部開放場所與部門，含隨後移入家庭者。部門的$`Q_e`$即為
    ┊ D-13所抽得的規模，容量為$`C_e=Q_e+g_{\text{D}}`$。名額與職位以在籍者計算，與當天是否外出無關。
    ┊ 職位依「教師之$`\lambda=2`$、上班族與業務員之$`\lambda=1`$、上班族之$`\lambda=2`$」的次序逐一
    ┊ 指派（亂數流11），第一、三批只含$`f^\ast_i=3`$者，第二批只含$`f^\ast_i\ge2`$者，沒有職位的人不
    ┊ 占用亂數。選中場所$`e`$的機率正比於剩餘名額，但排除該人在籍連結的場所，包含自己家中的商店或工
    ┊ 作室，不論此人是否為經營者；教師限於部門。移入家庭者由經營者占用1個職位，因此起始的剩餘名額為
    ┊ $`Q_e-1`$，其餘者為$`Q_e`$。
    └─

    條文分由三個函式實現：開放場所在此，部門在g_departments，職位的指派在g_posts。
    符號對照：
        n ↔ $\lceil\nu N\rceil$：開放場所數
        C ↔ $C_e$：一日容納人數
        Q ↔ $Q_e$：職位數
        s：型別s(e)
    回傳(型別, 容量, 職位數)。
    """
    n = math.ceil(dec(p.venue_pc) * N)                    # 〈開放場所共$\lceil\nu N\rceil$個〉
    u = stream(seed, 9).random((2, n))
    C = p.c_min + inv(pl_weights(p.beta, p.c_min, p.c_max), u[0])      # 〈容量$C_e\sim\text{PL}(\beta;c_{\min},c_{\max})$（亂數$u^{(9a)}$）〉
    lo, hi = np.array(p.type_rng).T
    tw = np.array(p.type_w, float)
    s = np.array([OPEN[int(inv(tw * ((lo <= c) & (c <= hi)), x))] for c, x in zip(C, u[1])], dtype=int)      # 〈型別依$q^{\text{type}}_s[C_e\in J_s]$抽取（亂數$u^{(9b)}$）〉
    Q = np.array([min(int(c), p.q_cap, max(1, math.ceil(dec(p.staff_rate) * int(c)))) for c in C], dtype=int)      # 〈職位數$Q_e=\min\{C_e,\bar Q,\max(1,\lceil\rho C_e\rceil)\}$〉
    return s, C, Q


@spec("G-13")
def g_operators(p, N, g, home, emp, te, cg, sit, wards, vs, vQ, seed):
    r"""選出三種營業家庭的經營者；各家庭至多一名，因此三組人的家庭互不重複。

    ┌─ 規範 G-13
    │ **營業家庭。** 營業家庭有三種：保母家$`K_{\text{N}}`$戶（G-06）、家庭商店$`K_{\text{S}}`$戶與
    ┊ 居家工作室$`K_{\text{W}}`$戶。年齡組屬於$`\Gamma(\text{OW})`$、且不是負責人的就業者，依亂數
    ┊ $`u^{(15)}`$排序後，每個家庭只保留排在最前面的一人，留下的$`K`$人稱為候選經營者。先由前往後選
    ┊ 出$`K_{\text{N}}`$名保母，略過家中有送居家托育幼兒的人；其餘的候選經營者，包含剛才略過的人，依
    ┊ 原次序先取$`K_{\text{S}}`$名經營家庭商店，再取$`K_{\text{W}}`$名經營居家工作室。被選出的人
    ┊ $`r_i=\text{OW}`$。令$`X_{\text{S}}`$為型別屬於$`\mathcal{B}`$（即餐廳、商店與診所）且職位不超
    ┊ 過$`\bar Q_{\text{H}}`$的開放場所，則
    │
    │ ```math
    │ K_{\text{S}}=\min\bigl\{\lfloor\eta\lceil\nu 
    ┊ N\rceil+\tfrac12\rfloor,\;|X_{\text{S}}|,\;K-K_{\text{N}}\bigr\},\qquad 
    ┊ K_{\text{W}}=\min\bigl\{\lfloor\nu_{\text{W}}N+\tfrac12\rfloor,\;K-K_{\text{N}}-K_{\text{S}}\bigr\}.
    │ ```
    │
    │ $`X_{\text{S}}`$依亂數$`u^{(16)}`$排序，前$`K_{\text{S}}`$個依序移入各家庭商店經營者的家；職位
    ┊ 不超過$`\bar Q_{\text{H}}`$的部門依亂數$`u^{(17)}`$排序，前$`K_{\text{W}}`$個依序移入各居家工
    ┊ 作室經營者的家。場所$`e`$移入規模為$`X_h`$的家庭之後，該家庭的營業別為$`e`$的型別，容量為
    ┊ $`X_h+C_e-1`$，名額為$`X_h+Q_e-1`$，減1是因為經營者同時是同住者與工作者；$`e`$不再是獨立的場
    ┊ 所。保母家的營業別為sitter，容量與名額都是$`X_h`$加上受托幼兒數。此後$`E`$即告固定。
    └─

    條文分由兩個函式實現：經營者在此，場所的移入在g_premises；移入後的容量與名額在backbone計算。
    符號對照：
        x：候選經營者，依亂數排序且家庭互異，人數為K
        n_sit ↔ $K_{\text{N}}$：保母家的戶數
        n_shop ↔ $K_{\text{S}}$：家庭商店的戶數
        n_studio ↔ $K_{\text{W}}$：居家工作室的戶數
        vs、vQ：開放場所的型別與職位數
    回傳(保母, 商店經營者, 工作室經營者)，各為人的編號，依選出的次序排列。
    """
    u = stream(seed, 15).random(N)
    able = emp & np.isin(g, p.role_bands(OW))             # 〈年齡組屬於$\Gamma(\text{OW})$〉
    able[np.r_[te, cg].astype(int)] = False               # 〈且不是負責人的就業者〉
    x = np.flatnonzero(able)
    x = x[np.argsort(u[x], kind="stable")]                # 〈依亂數$u^{(15)}$排序〉；就業者都住在家庭中，home必不為-1
    x = x[np.sort(np.unique(home[x], return_index=True)[1])]      # 〈每個家庭只保留排在最前面的一人〉：return_index為首次出現的位置
    n_sit = len(wards)
    free = x[~np.isin(home[x], home[sit >= 0])]           # 〈略過家中有送居家托育幼兒的人〉
    if len(free) < n_sit:
        raise Infeasible("F-4：可擔任保母的候選經營者少於居家托育的單元數")
    nanny = free[:n_sit]
    x = x[~np.isin(x, nanny)]                             # 〈其餘的候選經營者，包含剛才略過的人〉
    fit = int((np.isin(vs, BUSINESS) & (vQ <= p.home_staff)).sum())      # X_S的個數
    half = Fraction(1, 2)
    n_shop = min(math.floor(dec(p.home_shop_p) * len(vs) + half), fit, len(x))      # 〈$\lfloor\eta\lceil\nu N\rceil+\tfrac12\rfloor$〉、X_S的個數與〈$K-K_{\text{N}}$〉三者取最小
    n_studio = min(math.floor(dec(p.studio_pc) * N + half), len(x) - n_shop)        # 〈$\lfloor\nu_{\text{W}}N+\tfrac12\rfloor$〉與〈$K-K_{\text{N}}-K_{\text{S}}$〉取最小
    return nanny, x[:n_shop], x[n_shop:n_shop + n_studio]      # 〈依原次序先取$K_{\text{S}}$名經營家庭商店，再取$K_{\text{W}}$名經營居家工作室〉


@spec("G-09")
def g_departments(p, r, f, vQ, n_shop, n_studio, seed):
    r"""逐一產生公司部門，直到職位足夠，且小型部門足以供居家工作室使用（條文見g_venues）。

    符號對照：
        n_shop ↔ $K_{\text{S}}$：家庭商店的戶數
        n_studio ↔ $K_{\text{W}}$：居家工作室的戶數
        d_te ↔ $D_{\text{TE}}$：教師所需的部門職位數
        demand ↔ $D$：全部所需職位數
        spare ↔ $\bar Q+\bar Q_{\text{H}}$：多留的職位，使任何人排除已連結的場所之後仍有職位可選（T-09）
        team：各部門的規模，依產生次序
        tot：部門職位總和
        small：職位不超過Q̄_H的部門數
    回傳team。
    """
    d_te = int(((r == TE) & (f == 3)).sum())              # 〈$D_{\text{TE}}$為$f^\ast_i=3$的教師人數〉
    work = np.isin(r, (WK, FW))
    demand = d_te + int((f[work] - 1).sum()) + n_shop + n_studio      # 〈$D=D_{\text{TE}}+\sum_{r_i\in\{\text{WK},\text{FW}\}}(f^\ast_i-1)+K_{\text{S}}+K_{\text{W}}$〉
    spare, open_q = p.q_cap + p.home_staff, int(vQ.sum())
    tw, rng, team, tot, small = team_weights(p), stream(seed, 10), [], 0, 0
    while small < n_studio or tot < d_te + n_studio + spare or open_q + tot < demand + spare:      # 〈每次抽取之前先檢查，直到職位不超過$\bar Q_{\text{H}}$的部門至少有$K_{\text{W}}$個，且同時滿足〉兩個不等式；迴圈條件為其否定
        x = 1 + int(inv(tw, rng.random()))               # 〈每個部門以一次Inv由規模1至$\max_c\max I_c$（預設為29）抽出（亂數流10）〉
        team.append(x)
        tot += x
        small += x <= p.home_staff
    return np.array(team, dtype=int)                      # 〈部門的$Q_e$即為D-13所抽得的規模〉


@spec("G-13")
def g_premises(p, vs, vQ, team, n_shop, n_studio, seed):
    r"""選出要移入家庭的開放場所與部門（條文見g_operators）。

    符號對照：
        shops ↔ $X_{\text{S}}$：可設在住家的開放場所
        rooms：可設在住家的部門
    回傳移入者在「全部開放場所、全部部門」這個排列中的位置，前n_shop個為家庭商店，其後為居家工作室；
    第x個由第x名經營者接收。
    """
    shops = np.flatnonzero(np.isin(vs, BUSINESS) & (vQ <= p.home_staff))      # 〈且職位不超過$\bar Q_{\text{H}}$的開放場所〉；開放場所中屬於𝓑者即餐廳、商店與診所
    rooms = np.flatnonzero(team <= p.home_staff)
    a, b = stream(seed, 16).random(len(vs)), stream(seed, 17).random(len(team))
    return np.r_[shops[np.argsort(a[shops], kind="stable")][:n_shop],         # 〈$X_{\text{S}}$依亂數$u^{(16)}$排序，前$K_{\text{S}}$個依序移入〉
                 len(vs) + rooms[np.argsort(b[rooms], kind="stable")][:n_studio]]      # 〈部門依亂數$u^{(17)}$排序，前$K_{\text{W}}$個依序移入〉


@spec("G-09")
def g_posts(p, r, f, s, left, own, seed):
    r"""將職位逐一指派給在籍的教師、上班族與業務員（條文見g_venues）。

    符號對照：
        s：全部開放場所與部門的型別，依產生次序；移入家庭者仍占原來的位置
        left：各職場的剩餘名額；移入家庭者已扣除經營者的1個職位
        own：每人家中的營業場所在s中的位置，沒有者為-1；保母家不在s之中
        order：(人, 標籤)的指派次序
        first：每人標籤1的職場，供標籤2排除
        lab ↔ $\lambda$：標籤1或2
    回傳[(人, 職場在s中的位置, 標籤)]。
    """
    left = left.astype(float)                             # astype產生新陣列，不改動傳入者
    isdept = s == DEPT
    work = np.isin(r, (WK, FW))
    order = [(i, 2) for i in np.flatnonzero((r == TE) & (f == 3))]      # 〈教師之$\lambda=2$、上班族與業務員之$\lambda=1$、上班族之$\lambda=2$〉
    order += [(i, 1) for i in np.flatnonzero(work & (f >= 2))]          # 每一批內依人的編號遞增
    order += [(i, 2) for i in np.flatnonzero(work & (f == 3))]          # 業務員沒有第二固定分身點（表2；V-03），f不會是3，故這一批只有上班族
    u = stream(seed, 11).random(len(order))               # 〈逐一指派（亂數流11）〉
    first, out = {}, []
    for (i, lab), x in zip(order, u):
        w = left * isdept if r[i] == TE else left.copy()  # 〈選中場所$e$的機率正比於剩餘名額〉；〈教師限於部門〉
        if i in first:
            w[first[i]] = 0                               # 〈但排除該人在籍連結的場所〉
        if own[i] >= 0:
            w[own[i]] = 0                                 # 〈包含自己家中的商店或工作室，不論此人是否為經營者〉
        e = int(inv(w, x))
        left[e] -= 1
        if lab == 1:
            first[i] = e
        out.append((int(i), e, lab))
    return out


@spec("G-10")
def g_outing(p, g, r, seed):
    r"""決定每人當天是否外出。

    ┌─ 規範 G-10
    │ **當天是否外出。** 令$`\pi(r,g)=\pi_{\text{child}}`$（$`r=\text{ST}`$且$`g\le2`$時），其餘為
    ┊ $`\pi_r`$。$`o_i=[u^{(14)}_i<\pi(r_i,g_i)]`$。若$`o_i=1`$，則$`f_i=f^\ast_i`$，且第$`i`$人依
    ┊ G-04、G-06、G-09與G-13取得標籤1與2的分身點；若$`o_i=0`$，則$`f_i=1`$，當天不產生標籤1與2的分身
    ┊ 點，但其在各場所的名額$`Q_e`$不變。
    └─

    符號對照：
        pi ↔ $\pi(r,g)$：以[角色, 年齡組]為索引的外出機率表
    回傳o：1為外出，0為未外出。條文後半（依o_i取得或去除固定分身點）在backbone組合M時實現。
    """
    pi = np.array([[p.outing(a, b) for b in range(14)] for a in range(NR)], float)      # 〈$\pi(r,g)=\pi_{\text{child}}$（$r=\text{ST}$且$g\le2$時），其餘為$\pi_r$〉
    return (stream(seed, 14).random(len(r)) < pi[r, g]).astype(int)      # 〈$o_i=[u^{(14)}_i<\pi(r_i,g_i)]$〉


@spec("G-11")
def g_random_count(p, r, o, f, seed):
    r"""外出者的造訪場所數服從截斷冪次律，扣除固定去處後即為隨機分身點數。

    ┌─ 規範 G-11
    │ **造訪場所數與隨機分身點數。** 對$`o_i=1`$者，令下界$`m_1=\max\{1,f_i-1\}`$，上界
    ┊ $`m_2=f_i-1+k^{\max}(r_i,f_i)`$，
    │
    │ ```math
    │ z_i\sim\text{PL}(\alpha_{r_i};m_1,m_2),\qquad k_i=z_i-(f_i-1).
    │ ```
    │
    │ 對$`o_i=0`$者，$`k_i=0`$。亂數$`u^{(12)}_i`$無論是否用到，每人都占用一個。固定去處先占去造訪
    ┊ 數，剩餘的才是隨機分身點；例如只有一個職場的上班族，$`z_i=1`$表示當天只去上班，$`k_i=0`$。
    └─

    符號對照：
        lo ↔ $m_1$：造訪場所數的下界
        hi ↔ $m_2$：造訪場所數的上界
        k ↔ $k_i$：隨機分身點的目標數
    傳入的f已是當天的f_i（未外出者為1）。回傳k。
    """
    u = stream(seed, 12).random(len(r))                   # 〈無論是否用到，每人都占用一個〉
    k = np.zeros(len(r), dtype=int)                       # 〈對$o_i=0$者，$k_i=0$〉
    for a, b in {(int(x), int(y)) for x, y, go in zip(r, f, o) if go}:      # 角色與固定數相同者，分布相同
        x = (r == a) & (f == b) & (o == 1)
        lo, hi = max(1, b - 1), b - 1 + kmax(p, a, b)     # 〈下界$m_1=\max\{1,f_i-1\}$，上界$m_2=f_i-1+k^{\max}(r_i,f_i)$〉
        k[x] = lo + inv(pl_weights(p.alpha[a], lo, hi), u[x]) - (b - 1)      # z=lo+Inv，再減去固定去處數f-1
    return k


@spec("G-12")
def g_attach(p, w, seed, trace=None, progress=None):
    r"""逐一為每次造訪選擇場所；人多而未額滿的場所較容易被選中。

    ┌─ 規範 G-12
    │ **隨機分身點的偏好依附。** 將全部造訪$`(i,j)`$，$`1\le j\le k_i`$，依亂數$`u^{(13a)}`$排序，然
    ┊ 後逐一處理。處理某次造訪時，$`n_e`$與$`n^{\text{B}}_e`$（D-16）為場所$`e`$當下已有的人數與對外
    ┊ 人數，包含當天到場的固定成員（即已在$`\mathcal{M}`$中者，不含未外出者）與先前已指派的訪客；可
    ┊ 行集合為
    │
    │ ```math
    │ \Lambda=\{e:\;\kappa(e)\in\Omega(r_i),\;(i,e)\notin\mathcal{M},\;n_e<C_e\}.
    │ ```
    │
    │ 若$`\Lambda\neq\varnothing`$，則以機率
    │
    │ ```math
    │ \Pr(e)=\frac{(n^{\text{B}}_e+\delta)^{\gamma}}{\sum_{e'\in\Lambda}(n^{\text{B}}_{e'}+\delta)^{\gamma}},\qquad
    ┊  e\in\Lambda
    │ ```
    │
    │ 選擇場所（亂數$`u^{(13b)}`$），將$`(i,e)`$加入$`\mathcal{M}`$，標籤為$`2+j`$，並令$`n_e`$加1，
    ┊ $`n^{\text{B}}_e`$隨之加1；若$`\Lambda=\varnothing`$，則該次造訪不實現，並計入未實現造訪數（
    ┊ D-03），其亂數$`u^{(13b)}`$略過不用，不影響其他造訪的亂數。
    └─

    符號對照：
        w：backbone回傳的網絡，只含固定分身點；本函式只讀取，不改動它
        i_, j_ ↔ $(i,j)$：第v次造訪屬於第i_[v]人的第j_[v]個隨機分身點，依字典序編號
        n ↔ $n_e$：各場所當下已有的人數，隨指派即時更新
        m ↔ $n^{\text{B}}_e$：各場所當下的對外人數，不計營業家庭中經營者以外的同住者
        E ↔ $\Omega(r_i)$：該角色可及的場所
        ok ↔ $\Lambda$：E之中哪些屬於可行集合
        x：選擇權重，不可行者為0
        own：每人已連結的場所
        lost：未實現的造訪數
    trace若為串列，記錄每次選擇時各可行場所的對外人數與被選場所的對外人數，供估計γ使用；progress為進度回呼，只供介面顯示。
    兩者都不影響結果。回傳(新增的分身點, 未實現數)。
    """
    n, m = place_count(w), public_count(w)                # 〈包含當天到場的固定成員（即已在$\mathcal{M}$中者，不含未外出者）〉
    i_ = np.repeat(np.arange(w.N), w.k)                   # 〈全部造訪$(i,j)$，$1\le j\le k_i$〉
    j_ = np.concatenate([np.arange(1, x + 1) for x in w.k]) if len(i_) else np.array([], int)
    u = stream(seed, 13).random((2, len(i_)))             # 第0列為u^(13a)，第1列為u^(13b)
    own = [set() for _ in range(w.N)]
    for i, e in zip(w.mi.tolist(), w.me.tolist()):
        own[i].add(e)
    elig = {a: np.flatnonzero(np.isin(public_type(w), p.random_types(a))) for a in range(NR)}      # 〈$\kappa(e)\in\Omega(r_i)$〉，每個角色只算一次
    where = {a: {int(e): x for x, e in enumerate(E)} for a, E in elig.items()}         # 場所編號→在elig[a]中的位置
    new, lost = [], 0
    step = max(1, len(i_) // 100)
    for done, v in enumerate(np.argsort(u[0], kind="stable")):      # 〈依亂數$u^{(13a)}$排序，然後逐一處理〉
        if progress and done % step == 0:
            progress(done / len(i_))
        i = int(i_[v])
        a = int(w.r[i])
        E = elig[a]
        ok = n[E] < w.C[E]                                # 〈$n_e<C_e$〉
        for e in own[i]:
            if e in where[a]:
                ok[where[a][e]] = False                   # 〈$(i,e)\notin\mathcal{M}$〉
        if not ok.any():                                  # 〈若$\Lambda=\varnothing$，則該次造訪不實現，並計入未實現造訪數（D-03）〉
            lost += 1
            continue                                      # u[1, v]〈略過不用，不影響其他造訪的亂數〉
        x = np.where(ok, (m[E] + float(p.delta)) ** float(p.gamma), 0.0)      # float避免整數次方溢位（亂數約定第7項）；選擇機率的分子(n^B_e+δ)^γ；分母由inv的總和承擔
        z = int(inv(x, u[1, v]))                          # 〈選擇場所（亂數$u^{(13b)}$）〉
        if trace is not None:
            trace.append((m[E[ok]].copy(), int(m[E[z]])))
        e = int(E[z])
        n[e] += 1                                         # 〈並令$n_e$加1，$n^{\text{B}}_e$隨之加1〉
        m[e] += 1
        own[i].add(e)
        new.append((i, e, 2 + int(j_[v])))                # 〈將$(i,e)$加入$\mathcal{M}$，標籤為$2+j$〉
    return new, lost


# ==================== 第6.3節 執行流程 ====================
def backbone(p, N, seed):
    r"""依表4第1至15列執行G-01～G-11與G-13，得到只含固定分身點的網絡。

    ┌─ 規範 執行流程
    │ | 次序 | 函式 | 條文 | 亂數流 | 產生的量 |
    │ |--:|:--|:--|:--|:--|
    │ | 1 | `g_ages` | G-01 | 1 | 年齡組$`g_i`$，以及機構住民 |
    │ | 2 | `g_students` | G-04 | 4 | 學生、學制、住宿生與安親補習班$`x_i`$ |
    │ | 3 | `g_households` | G-02 | 2 | 各戶規模$`X_h`$（截尾後） |
    │ | 4 | `g_homes` | G-03 | 3 | 住在家庭中的每個人所屬的家庭 |
    │ | 5 | `g_employment` | G-05 | 5 | 就業者，以及CH、NU、HM、EL、DC、SE |
    │ | 6 | `g_units` | G-06 | 6 | 寢室、班級與照顧單元及其負責人，居家托育的編組；至此根分身點確定 
    ┊ |
    │ | 7 | `g_venues` | G-09 | 9 | 開放場所的型別、容量與職位數 |
    │ | 8 | `g_operators` | G-13 | 15 | 三種營業家庭的經營者 |
    │ | 9 | `g_fieldworkers` | G-07 | 7 | FW與WK；連同已選出的TE、CG與OW，至此$`r_i`$全部確定 |
    │ | 10 | `g_fixed_count` | G-08 | 8 | 在籍固定分身點數$`f^\ast_i`$ |
    │ | 11 | `g_departments` | G-09 | 10 | 各部門的規模 |
    │ | 12 | `g_premises` | G-13 | 16、17 | 移入家庭的開放場所與部門；至此$`E`$全部確定 |
    │ | 13 | `g_posts` | G-09 | 11 | 教師、上班族與業務員的在籍職位 |
    │ | 14 | `g_outing` | G-10 | 14 | 外出狀態$`o_i`$ |
    │ | 15 | `g_random_count` | G-11 | 12 | 隨機分身點目標數$`k_i=z_i-(f_i-1)`$ |
    │ | 16 | `g_attach` | G-12 | 13 | 隨機分身點，完成$`\mathcal{M}`$與$`\lambda`$ |
    └─

    回傳(網絡, f)，其中f為當天的固定分身點數f_i。
    """
    validate(p)                                           # 定義域：ϑ滿足V-01至V-05
    for x, low, text in ((N, 1, "N必須為正整數"), (seed, 0, "種子必須為非負整數")):      # 定義域的其餘部分；不接受布林值、小數與文字
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < low:
            raise ValueError(text)
    N = int(N)
    # 人口、居住與角色
    g, inst = g_ages(p, N, seed)
    stu, level, dorm, cram = g_students(p, g, inst, seed)
    housed = (inst < 0) & ~dorm                           # 住宿生與機構住民的居住場所是寢室或舍房，不計入任何家庭
    size = g_households(p, int(housed.sum()), seed)
    home = g_homes(p, g, housed, size, seed)
    r, emp, care = g_employment(p, g, inst, home, size, stu, seed)
    kind, count, at, te, cg, sit, wards = g_units(p, g, inst, level, dorm, cram, care, emp, seed)
    vs, vC, vQ = g_venues(p, N, seed)
    nanny, keeper, maker = g_operators(p, N, g, home, emp, te, cg, sit, wards, vs, vQ, seed)
    r = g_fieldworkers(p, r, emp, te, cg, np.r_[nanny, keeper, maker], seed)
    # 在籍的固定分身點與職場。職場依「全部開放場所、全部部門」排列，moved為其中移入家庭者的位置
    f = g_fixed_count(p, r, cram, seed)
    team = g_departments(p, r, f, vQ, len(keeper), len(maker), seed)
    moved = g_premises(p, vs, vQ, team, len(keeper), len(maker), seed)
    ws, wC, wQ = np.r_[vs, np.full(len(team), DEPT)], np.r_[vC, team + p.dept_guest], np.r_[vQ, team]      # 部門容量為Q_e+g_D（G-09）
    # 家庭的營業別、容量與名額；未營業者的容量與名額即同住人數（A-11）
    nh, host = len(size), home[np.r_[keeper, maker]]
    ht, hC, hQ = np.full(nh, NONE), size.copy(), size.copy()
    ht[host], ht[home[nanny]] = ws[moved], SITTER
    hC[host] += wC[moved] - 1                             # 減1是因為經營者同時是同住者與工作者（G-13）
    hQ[host] += wQ[moved] - 1
    hC[home[nanny]] += wards                              # 保母家的容量與名額為同住人數加上受托幼兒數（G-13）；第x名保母對應wards的第x項
    hQ[home[nanny]] += wards
    # 場所編號（亂數約定第4項）：家庭、各單元、開放場所、部門；移入家庭者不另編號，place為各職場的場所編號
    stay = np.setdiff1d(np.arange(len(ws)), moved)
    place = np.empty(len(ws), dtype=int)
    place[stay], place[moved] = nh + len(kind) + np.arange(len(stay)), host
    seats = count + (kind != DORM)                        # 宿舍寢室以外的單元多1席，供負責人使用（G-06）
    s = np.r_[np.full(nh, HOME), kind, ws[stay]]
    t = np.r_[ht, np.full(len(kind) + len(stay), NONE)]
    C = np.r_[hC, seats, wC[stay]]
    Q = np.r_[hQ, seats, wQ[stay]]                        # 名額以在籍者計，不因當天未外出而改變（G-10）
    # 職位
    left, shop = wQ.copy(), np.full(nh + 1, -1)           # shop為各家庭的營業場所在ws中的位置；末尾多1格供home為-1者使用
    left[moved] -= 1
    shop[host] = moved
    posts = g_posts(p, r, f, ws, left, shop[home], seed)
    # 標籤0：根分身點，人人都有。住宿生與機構住民的根是寢室或舍房，其餘的人是家庭（G-06）
    M = [(i, int(nh + at[0, i] if at[0, i] >= 0 else home[i]), 0) for i in range(N)]
    # 當天外出者才有標籤1與2的分身點；未外出者的f_i為1（G-10）
    o = g_outing(p, g, r, seed)
    f = np.where(o == 1, f, 1)
    M += [(int(i), nh + int(at[a, i]), a) for a in (1, 2) for i in np.flatnonzero((at[a] >= 0) & (o == 1))]      # 班級、照顧單元與安親補習班
    M += [(int(i), int(home[nanny[sit[i]]]), 1) for i in np.flatnonzero((sit >= 0) & (o == 1))]      # 保母家
    M += [(i, int(place[e]), lab) for i, e, lab in posts if o[i]]      # 職場
    k = g_random_count(p, r, o, f, seed)
    return _world(g, r, o, k, s, t, C, Q, M), f


def _world(g, r, o, k, s, t, C, Q, M):
    """由各陣列與[(人, 場所, 標籤)]建立World；分身點依(人, 場所)遞增排列，即D-14的正規排序。"""
    M = np.array(sorted(M), dtype=np.int64).reshape(-1, 3)
    a = lambda x: np.asarray(x, dtype=np.int64)
    return World(a(g), a(r), a(o), a(k), a(s), a(t), a(C), a(Q), M[:, 0], M[:, 1], M[:, 2])


def generate(p, N, seed, trace=None, progress=None):
    """完整的生成程序𝒢(ϑ,N,ω)：表4第1至16列。

    回傳(網絡, 未實現的造訪數)。trace與progress的用途見g_attach，兩者都不影響結果。
    參數、N或種子不屬於定義域時拋出ValueError；前置條件不成立時拋出Infeasible；都不會產生任何網絡。
    """
    w, _ = backbone(p, N, seed)
    new, lost = g_attach(p, w, seed, trace, progress)
    M = list(zip(w.mi.tolist(), w.me.tolist(), w.ml.tolist())) + new
    return _world(w.g, w.r, w.o, w.k, w.s, w.t, w.C, w.Q, M), lost
