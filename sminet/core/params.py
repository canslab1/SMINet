r"""參數、角色模板與參數合法性條件 V-01～V-05。

本檔對應README第3節：
    第3.1節  場所型別、年齡組          TYPES、BANDS
    第3.2節  表2 角色模板              Params.fixed_types、random_types、role_bands
    第3.3節  表3 參數、預設值與來源    Params的各欄位
    第3.5節  V-01～V-05               v01～v05、violations、validate

表2、表3的內容由verification/verify.py（第1b、1c項）與README逐格比對；每個欄位上方「〔符號〕說明」
的註解與表3的符號欄、說明欄逐字相同，由tools/sync_spec.py核對。

註解的共同寫法（全專案一致）：
    ┌─ 規範 條號 … └─    README條文，逐字相同，可互相轉換
    角括號內的引文        該行程式實現的條文語句，必須逐字出自所屬條文
    變數 ↔ $符號$         程式變數與數學符號的對應
"""
from __future__ import annotations
import math
from dataclasses import dataclass, fields
from .registry import spec

# 角色集合𝓡，次序即為資料表role欄的整數編碼0～12（D-14）
ROLES = ("CH", "ST", "TE", "WK", "FW", "HM", "EL", "SE", "NU", "DC", "IN", "CG", "OW")
ROLE_ZH = ("居家幼兒", "學生", "教師", "一般上班族", "外勤業務員", "居家成人", "與人同住長者", "獨居老人",
           "送托幼兒", "日照長者", "機構住民", "照顧與補教人員", "自家經營者")
CH, ST, TE, WK, FW, HM, EL, SE, NU, DC, IN, CG, OW = range(13)
NR = len(ROLES)

# 場所型別𝓢與營業別𝓑共用的代碼0～20，次序即為資料表type與business兩欄的整數編碼（D-14）。前三類是統稱，各包含數種實際場所；
# sitter只作為營業別，代表設在保母家中的居家托育，不是獨立的場所型別
TYPES = ("home", "dorm", "ltc", "jail",                       # 家庭類：休息、過夜與睡眠之處
         "class", "cram",                                     # 學校類：成員絕大多數為學生
         "nursery", "sitter", "daycare", "dept",              # 職場類：白天前往、不過夜
         "rest", "shop", "clinic", "bar", "club", "bus", "museum", "gym", "rink", "cinema", "mall")      # 開放場所
TYPE_ZH = ("家庭", "宿舍寢室", "長照寢室", "矯正舍房", "班級教室", "安親補習班", "托嬰中心", "居家托育", "日照中心", "公司部門",
           "餐廳小吃", "商店", "診所", "餐酒館", "社團", "客運巴士", "博物館", "運動場館", "溜冰館", "電影院", "百貨商場")
HOME, DORM, LTC, JAIL, CLASS, CRAM, NURSERY, SITTER, DAYCARE, DEPT = range(10)
OPEN = tuple(range(10, 21))                                   # 開放場所𝓞：自rest起的後11種型別
REST, SHOP, CLINIC = OPEN[:3]
RESIDENCE = (HOME, DORM, LTC, JAIL)                           # 家庭類𝓗：只有這一類的場所可以成為根分身點
BUSINESS = (SITTER, DEPT, REST, SHOP, CLINIC)                 # 營業別𝓑：家庭可兼作保母家、工作室、餐廳、商店或診所（D-16）
NONE = -1                                                     # 沒有營業，即τ(e)=∅
BUSINESS_ZH = {SITTER: "保母家", DEPT: "居家工作室", REST: "家庭餐廳", SHOP: "家庭零售店", CLINIC: "家庭診所"}      # 營業家庭的名稱，供圖表與介面使用
CATEGORY_ZH = ("家庭類", "學校類", "職場類", "開放場所")
CATEGORY = (0, 0, 0, 0, 1, 1, 2, 2, 2, 2) + (3,) * len(OPEN)      # 各代碼所屬的類別（README第3.1節）
UNITS = (DORM, LTC, JAIL, CRAM, NURSERY, SITTER, DAYCARE)     # 以房間或照顧單元為接觸單位的型別；次序與unit_size相同；其中sitter設在保母家中
STAFFED = (LTC, JAIL, CRAM, NURSERY, DAYCARE)                 # 𝓤：每個單元須有一名照顧與補教人員的型別

LEVELS = ("K", "E", "J", "S", "U")      # 學制：幼、小、中、高、大專；次序與class_size、level_w的欄相同
# 年齡組𝓐＝{0,…,13}
BANDS = ("0-5", "6-11", "12-14", "15-19", "20-24", "25-29", "30-34", "35-39",
         "40-44", "45-49", "50-54", "55-59", "60-64", "65+")
YOUTH = 3      # 年齡組3，15–19歲：可住宿舍的最低年齡組
ADULT = 4      # 成年：年齡組不小於4，即20歲以上
ELDER = 13     # 長者：第13組，65歲以上


@dataclass(frozen=True)
class Params:
    r"""表3的全部參數。物件不可變，因此可安全地作為記憶化函式的鍵。

    各欄位的來源（官方、調查或假設）見其上方的說明。
    陣列的排列：13項者依ROLES，14項者依BANDS，11項者依OPEN，7項者依UNITS，5項者依LEVELS；
    w_rand與q_min依時間、體力、金錢；team_w與team_rng依部門規模的級距。
    """
    # --- 人口、家庭、就學與就業 ---
    # 〔$`q^{\text{age}}`$〕各年齡組人口（千人）；官方，見第3.4節
    age_w: tuple = (833.8, 1203.0, 569.0, 968.6, 1094.4, 1442.3, 1562.0, 1563.0,
                    1887.6, 2003.2, 1737.5, 1774.0, 1768.9, 4806.1)
    # 〔$`q^{\text{hh}}`$〕1至9人戶之百分比，9人以上併入9人；官方（DGBAS, n.d.-b，第28表）
    hh_w: tuple = (15.62, 33.55, 23.68, 17.08, 6.12, 2.76, 0.81, 0.24, 0.14)
    # 〔$`\chi`$〕65歲以上獨居比率；官方（DGBAS, 2021），見第3.4節
    solo_elder: float = 0.156
    # 〔$`p^{\text{stu}}`$〕各年齡組就學機率；官方換算，見第3.4節
    stu_p: tuple = (0.666, 1.0, 1.0, 0.904, 0.505, 0.061, 0, 0, 0, 0, 0, 0, 0, 0)
    # 〔$`q^{\text{lev}}`$〕年齡組0至5之學制分配（幼、小、中、高、大專）；官方換算
    level_w: tuple = ((1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 0, 1, 0, 0),
                      (0, 0, 0, 0.637, 0.363), (0, 0, 0, 0, 1), (0, 0, 0, 0, 1))
    # 〔$`c_L`$〕設定的平均每班人數，實際平均不超過此值（G-06）；小、中、高為官方（MOE, 2025a），幼與大專為假設
    class_size: tuple = (20, 23.0, 26.3, 31.2, 40)
    # 〔$`p^{\text{emp}}`$〕未就學者之就業機率；官方換算，見第3.4節
    emp_p: tuple = (0, 0, 0, 0.891, 0.876, 0.931, 0.891, 0.901, 0.874, 0.833, 0.786, 0.627, 0.435, 0.105)
    # 〔$`q^{\text{team}}`$〕就業者依職場規模級距之人數（千人）；官方（DGBAS, 2026，表21）
    team_w: tuple = (1018, 3701, 6926)
    # 〔$`I_c`$〕部門規模級距；前兩級為官方級距，30人以上職場拆為10至29人之部門為假設
    team_rng: tuple = ((1, 1), (2, 9), (10, 29))
    # 〔$`\phi`$〕外勤業務員占就業者之比率，母數不含教師、照顧與補教人員及自家經營者（G-07）；假設
    fw_share: float = 0.05
    # --- 居住於家庭以外、托育、日照與課後班 ---
    # 〔$`p^{\text{ltc}}`$〕各年齡組居住於長照機構之機率；總數為官方（Ministry of Health and Welfare [MOHW], 2025a），全部歸於65歲以上為假設，見第3.4節
    ltc_p: tuple = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0205)
    # 〔$`p^{\text{jail}}`$〕各年齡組收容於矯正機關之機率；總數為官方（Ministry of Justice [MOJ], 2026），年齡依新入監受刑人換算（MOJ, 2025）
    jail_p: tuple = (0, 0, 0, 0, 0.0060, 0.0060, 0.0046, 0.0046, 0.0043, 0.0043, 0.0030, 0.0030, 0.0019, 0.0006)
    # 〔$`p^{\text{dorm}}`$〕大專學生住在宿舍或校外合租者之比率；官方換算（MOE, 2026），校外租屋者全部視為合租為假設
    dorm_p: float = 0.467
    # 〔$`p^{\text{cram}}_L`$〕各學制的學生在外出的平日參加安親班或補習班之機率；官方換算（MOHW, 2016, 2019），見第3.4節
    cram_p: tuple = (0, 0.53, 0.429, 0.196, 0)
    # 〔$`p^{\text{nur}}`$〕未就學幼兒送托嬰中心之比率；官方換算（MOHW, 2025b）
    nursery_p: float = 0.141
    # 〔$`p^{\text{sit}}`$〕未就學幼兒由保母居家托育之比率；官方換算（MOHW, 2025b）
    sitter_p: float = 0.103
    # 〔$`p^{\text{day}}`$〕未就業且與人同住之長者使用日照中心之比率；官方換算（MOHW, 2026）
    daycare_p: float = 0.0118
    # 〔$`c_u`$〕每間寢室或照顧單元設定的平均人數，實際平均不超過此值（G-06）；居家托育為官方換算，其餘為假設，其中長照、安親班、托嬰與日照參考法定標準，矯正機關參考戒護人力比，見第3.4節
    unit_size: tuple = (4, 6, 10, 15, 5, 1.03, 8)
    # --- 當天外出的機率 ---
    # 〔$`\pi_r`$〕各角色當天外出之機率；官方換算，見第3.4節；教師、照顧與補教人員為假設（每個單元須有負責人到場），居家幼兒為假設（與料理家事者相同），送托幼兒與日照長者為假設（平日必到），機構住民為假設（不外出），自家經營者為假設（與居家成人相同）
    out_p: tuple = (0.545, 0.80, 1.0, 0.863, 0.863, 0.517, 0.554, 0.554, 1.0, 1.0, 0, 1.0, 0.517)
    # 〔$`\pi_{\text{child}}`$〕未滿15歲學生當天外出之機率；假設，調查未涵蓋
    out_child: float = 1.0
    # --- 固定分身點（依角色） ---
    # 〔$`\mu_r`$〕固定分身點數之角色平均參數；依需求R-07；學生參加安親補習班者另加1（$`x_i`$）
    mu: tuple = (1, 2, 3, 2, 2, 1, 1, 1, 2, 2, 1, 2, 1)
    # 〔$`\sigma_r`$〕固定分身點數之角色標準差參數；假設
    sd: tuple = (0, 0, 0.35, 0.35, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    # 〔$`\ell_r`$〕固定分身點數下界；依表2
    f_lo: tuple = (1, 2, 2, 1, 2, 1, 1, 1, 2, 2, 1, 2, 1)
    # 〔$`h_r`$〕固定分身點數上界，等於模板長度；依表2
    f_hi: tuple = (1, 3, 3, 3, 2, 1, 1, 1, 2, 2, 1, 2, 1)
    # --- 每日資源：d = 0時間（預算恆為1天）、1體力、2金錢 ---
    # 〔$`w_{0,r,\lambda}`$〕固定分身點之時間權重；假設。當天沒有隨機分身點時，學生的安親補習班約3.3小時，官方每次補習為2.5至3.0小時，見第3.4節
    w_time: tuple = ((12,), (12, 7, 3), (12, 7, 3), (12, 8, 3), (12, 4), (12,), (12,), (12,), (12, 7), (12, 7), (12,), (12, 8), (12,))
    # 〔$`w_{1,r,\lambda}`$〕固定分身點之體力權重；假設
    w_energy: tuple = ((2,), (2, 5, 2), (2, 5, 2), (2, 6, 2), (2, 4), (2,), (2,), (2,), (2, 3), (2, 3), (2,), (2, 6), (2,))
    # 〔$`w_{2,r,\lambda}`$〕固定分身點之金錢權重；假設
    w_money: tuple = ((2,), (2, 1, 1), (2, 1, 1), (2, 1, 1), (2, 1), (2,), (2,), (2,), (2, 1), (2, 1), (2,), (2, 1), (2,))
    # 〔$`w^{\text{R}}_d`$〕隨機分身點之三種資源權重；正規化單位
    w_rand: tuple = (1, 1, 1)
    # 〔$`q_d`$〕每個隨機分身點之每日最小耗用量；時間為一天的2%（約29分鐘），假設；體力與金錢為正規化單位
    q_min: tuple = (0.02, 1, 1)
    # 〔$`b_{1,r}`$〕每日體力預算；假設。自家經營者為一般上班族的預算扣除職場所需，因為工作所需已在自家支出
    bud_energy: tuple = (6, 19, 22, 23, 44, 18, 12, 10, 9, 9, 6, 23, 17)
    # 〔$`b_{2,r}`$〕每日金錢預算；假設。自家經營者的算法與體力相同
    bud_money: tuple = (5, 11, 17, 17, 44, 14, 11, 9, 6, 8, 5, 17, 16)
    # --- 造訪場所數與隨機分身點 ---
    # 〔$`\alpha_r`$〕外出者造訪場所數之冪次指數；假設，與調查相符，見第9節
    alpha: tuple = (2.5, 2.5, 2.5, 2.5, 1.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5)
    # 〔$`\delta`$〕空場所之基礎吸引力；假設
    delta: float = 1.0
    # 〔$`\gamma`$〕偏好依附指數，1為線性；假設
    gamma: float = 1.0
    # --- 開放場所 ---
    # 〔$`\nu`$〕每人平均開放場所數；官方換算（DGBAS, n.d.-a），見第3.4節
    venue_pc: float = 0.025
    # 〔$`\beta`$〕開放場所容量之冪次指數；假設
    beta: float = 2.0
    # 〔$`c_{\min}`$〕開放場所一日容納人數之最小值；假設
    c_min: int = 10
    # 〔$`c_{\max}`$〕開放場所一日容納人數之cut-off；假設
    c_max: int = 1000
    # 〔$`q^{\text{type}}`$〕11種開放場所之抽取權重，只在容量符合$`J_s`$的型別之間比較，不是最終的數量比（G-09）；假設
    type_w: tuple = (30, 30, 10, 5, 5, 5, 2, 4, 1, 2, 4)
    # 〔$`J_s`$〕11種開放場所之一日容納人數範圍；假設
    type_rng: tuple = ((10, 400), (10, 200), (10, 120), (10, 160), (10, 120), (40, 120),
                       (100, 1000), (100, 1000), (100, 600), (100, 600), (200, 1000))
    # 〔$`\rho`$〕開放場所員工名額占一日容納人數之比率；假設
    staff_rate: float = 0.05
    # 〔$`\bar Q`$〕單一職場固定成員名額上限；假設
    q_cap: int = 29
    # 〔$`g_{\text{D}}`$〕部門在員工名額之外另可接待之訪客數；假設。員工未到場時，訪客也可使用其空位
    dept_guest: int = 4
    # --- 營業家庭 ---
    # 〔$`\eta`$〕開放場所中設在住家者之比率；官方換算（DGBAS, n.d.-c, n.d.-d, 2012）；全部由小型的餐廳、商店與診所承擔為假設，見第3.4節
    home_shop_p: float = 0.20
    # 〔$`\nu_{\text{W}}`$〕每人平均居家工作室數；官方換算（DGBAS, n.d.-c, 2012），見第3.4節
    studio_pc: float = 0.008
    # 〔$`\bar Q_{\text{H}}`$〕可設在住家之營業場所的職位數上限；依普查「未滿5人」級距（DGBAS, n.d.-e），以此為界為假設
    home_staff: int = 4
    # --- 超級節點 ---
    # 〔$`\varepsilon`$〕超級節點之上尾比率；定義
    eps_super: float = 0.01

    def __hash__(self):
        """參數不可變，雜湊值只算一次，供kmax的記憶化使用；與模型內容無關。"""
        h = self.__dict__.get("_h")
        if h is None:
            h = hash(tuple(getattr(self, f.name) for f in fields(self)))
            object.__setattr__(self, "_h", h)
        return h

    # ---- 表2 角色模板：結構常數，不屬於可調數值；三個函式分別為Θ、Ω、Γ ----
    def fixed_types(self, r, lab):
        """Θ(r,λ)：角色r的第λ個固定分身點可連結的型別；空的tuple即表2的「—」。λ=0為根分身點，依場所型別判定；其餘依對外型別判定（D-16）。"""
        work = (DEPT,) + OPEN                            # work＝{dept}∪𝓞：店家與診所也是其員工的職場
        table = {(ST, 0): (HOME, DORM), (IN, 0): (LTC, JAIL),
                 (ST, 1): (CLASS,), (ST, 2): (CRAM,), (TE, 1): (CLASS,), (TE, 2): (DEPT,),
                 (WK, 1): work, (WK, 2): work, (FW, 1): work,
                 (NU, 1): (NURSERY, SITTER), (DC, 1): (DAYCARE,), (CG, 1): STAFFED}
        return table.get((r, lab), (HOME,) if lab == 0 else ())

    def random_types(self, r):
        """Ω(r)：角色r的隨機分身點可連結的對外型別（D-16）。家庭類、學校類與照顧場所不在任何角色的Ω之中。"""
        if r == IN:
            return ()                                    # 機構住民不外出
        T = {n: j for j, n in enumerate(TYPES)}
        base = [T[x] for x in ("rest", "shop", "clinic", "bus", "museum", "gym", "cinema", "mall")]      # 其餘角色共有
        if r not in (EL, SE, DC):
            base.append(T["rink"])                       # EL、SE與DC不去溜冰館；仍在工作的長者屬於WK、FW或OW，不在此限
        if r == ST:
            base.append(T["club"])                       # 社團只有學生以隨機分身點連結（R-24）
        if r in (TE, WK, FW, HM, CG, OW):
            base.append(T["bar"])                        # 餐酒館限就業者與居家成人
        if r == FW:
            base.append(DEPT)                            # 業務員拜訪客戶公司
        return tuple(sorted(base))

    def role_bands(self, r):
        """Γ(r)：角色r允許的年齡組。"""
        return {CH: (0,), ST: tuple(range(0, 6)), TE: tuple(range(5, 13)), WK: tuple(range(3, 14)),
                FW: tuple(range(3, 14)), HM: tuple(range(3, 13)), EL: (13,), SE: (13,),
                NU: (0,), DC: (13,), IN: tuple(range(3, 14)), CG: tuple(range(5, 13)), OW: tuple(range(4, 14))}[r]

    # ---- 依索引取值 ----
    def weights(self, r, d):
        """(w_{d,r,0}, w_{d,r,1}, …)：角色r的固定分身點在第d種資源的權重。"""
        return (self.w_time, self.w_energy, self.w_money)[d][r]

    def budget(self, r, d):
        """b_{d,r}：第d種資源的每日預算；時間預算b_{0,r}對所有人都是1天。"""
        return (1, self.bud_energy[r], self.bud_money[r])[d]

    def outing(self, r, g):
        """π(r,g)：角色r、年齡組g的人當天外出的機率（G-10）；未滿15歲（g≤2）的學生用π_child。"""
        return self.out_child if r == ST and g <= 2 else self.out_p[r]


def _shape(x):
    """x的形狀：合法的單一數值為0，陣列為1，陣列的陣列為2；空陣列、各元素形狀不一或含不合法的數值時為None。

    合法的數值為整數或浮點數（不含布林值），且為0或絕對值介於10^-12與10^12之間；NaN、無限大與文字因此都不合法。
    """
    if isinstance(x, tuple):
        inner = {_shape(y) for y in x}
        return inner.pop() + 1 if len(inner) == 1 and None not in inner else None
    ok = isinstance(x, (int, float)) and not isinstance(x, bool) and (x == 0 or 1e-12 <= abs(x) <= 1e12)
    return 0 if ok else None


@spec("V-01")
def v01(p):
    r"""形狀、長度與數值型別正確，權重與機率合法。

    ┌─ 規範 V-01
    │ **形狀、型別與機率合法。** 每個參數的形狀（單一數值、陣列，或陣列的陣列）與表3的預設值相同；所
    ┊ 有數值皆為實數，不含布林值，且不為0者的絕對值落在$`[10^{-12},10^{12}]`$之內。依角色設定的陣列
    ┊ 長度為13，依年齡組設定的陣列長度為14，$`q^{\text{lev}}`$為$`|\Gamma(\text{ST})|=6`$列、每列5
    ┊ 項，$`c_L`$與$`p^{\text{cram}}_L`$為5項，$`c_u`$為7項，$`q^{\text{type}}`$與$`J_s`$為11項，
    ┊ $`w^{\text{R}}_d`$與$`q_d`$為3項，$`q^{\text{team}}`$與$`I_c`$等長，$`q^{\text{hh}}`$至少1項，
    ┊ $`I_c`$與$`J_s`$的每個元素恰為兩個端點。
    ┊ $`\ell_r,h_r,c_{\min},c_{\max},\bar Q,\bar Q_{\text{H}},g_{\text{D}}`$與$`I_c,J_s`$的端點皆為
    ┊ 絕對值不超過$`10^6`$的整數。所有權重向量非負且總和為正，所有機率與超級節點的比例
    ┊ $`\varepsilon`$落在$`[0,1]`$；互斥的機率之和不超過1，即$`p^{\text{nur}}+p^{\text{sit}}\le1`$，
    ┊ 且對每一個年齡組$`p^{\text{ltc}}_a+p^{\text{jail}}_a\le1`$。
    └─
    """
    if any(_shape(getattr(p, f.name)) != _shape(f.default) for f in fields(p)):   # 〈每個參數的形狀（單一數值、陣列，或陣列的陣列）與表3的預設值相同〉
        return False
    by_role = (p.out_p, p.mu, p.sd, p.f_lo, p.f_hi, p.w_time, p.w_energy, p.w_money, p.bud_energy, p.bud_money, p.alpha)
    size = (all(len(v) == NR for v in by_role)                                    # 〈依角色設定的陣列長度為13〉
            and all(len(v) == 14 for v in (p.age_w, p.stu_p, p.emp_p, p.ltc_p, p.jail_p))      # 〈依年齡組設定的陣列長度為14〉
            and len(p.level_w) == len(p.role_bands(ST)) and all(len(v) == 5 for v in p.level_w)      # 〈$q^{\text{lev}}$為$|\Gamma(\text{ST})|=6$列、每列5項〉
            and len(p.class_size) == len(p.cram_p) == len(LEVELS)                 # 〈$c_L$與$p^{\text{cram}}_L$為5項〉
            and len(p.unit_size) == len(UNITS)                                    # 〈$c_u$為7項〉
            and len(p.type_w) == len(p.type_rng) == len(OPEN)                     # 〈$q^{\text{type}}$與$J_s$為11項〉
            and len(p.w_rand) == len(p.q_min) == 3                                # 〈$w^{\text{R}}_d$與$q_d$為3項〉
            and len(p.team_w) == len(p.team_rng) and len(p.hh_w) >= 1             # 〈$q^{\text{team}}$與$I_c$等長，$q^{\text{hh}}$至少1項〉
            and all(len(v) == 2 for v in (*p.type_rng, *p.team_rng)))             # 〈$I_c$與$J_s$的每個元素恰為兩個端點〉
    if not size:
        return False                                                              # 長度不對時，以下各式沒有意義
    ints = (*p.f_lo, *p.f_hi, p.c_min, p.c_max, p.q_cap, p.home_staff, p.dept_guest, *(x for iv in (*p.team_rng, *p.type_rng) for x in iv))
    if not all(isinstance(x, int) and abs(x) <= 10 ** 6 for x in ints):                                 # 〈$\ell_r,h_r,c_{\min},c_{\max},\bar Q,\bar Q_{\text{H}},g_{\text{D}}$與$I_c,J_s$的端點皆為絕對值不超過$10^6$的整數〉
        return False
    ws = [p.age_w, p.hh_w, p.team_w, p.type_w, *p.level_w]
    ps = [*p.stu_p, *p.emp_p, *p.out_p, p.out_child, p.solo_elder, p.fw_share, p.staff_rate, p.eps_super, *p.ltc_p, *p.jail_p, *p.cram_p,
          p.dorm_p, p.nursery_p, p.sitter_p, p.daycare_p, p.home_shop_p]
    if any(a + b > 1 for a, b in ((p.nursery_p, p.sitter_p), *zip(p.ltc_p, p.jail_p))):      # 〈互斥的機率之和不超過1〉
        return False
    return (all(min(w) >= 0 and sum(w) > 0 for w in ws)                           # 〈所有權重向量非負且總和為正〉
            and all(0 <= x <= 1 for x in ps))                                     # 〈所有機率與超級節點的比例$\varepsilon$落在$[0,1]$〉


@spec("V-02")
def v02(p):
    r"""每一個可能的容量都有對應的場所型別，G-09抽取型別時權重不會全為0。

    ┌─ 規範 V-02
    │ **型別涵蓋。** 對每一個$`c\in\{c_{\min},\dots,c_{\max}\}`$，存在開放型別$`s`$使
    ┊ $`q^{\text{type}}_s>0`$且$`c\in J_s`$。
    └─
    """
    return all(any(w > 0 and lo <= c <= hi for w, (lo, hi) in zip(p.type_w, p.type_rng))      # 〈存在開放型別$s$使$q^{\text{type}}_s>0$且$c\in J_s$〉
               for c in range(p.c_min, p.c_max + 1))                                          # 〈對每一個$c\in\{c_{\min},\dots,c_{\max}\}$〉


@spec("V-03")
def v03(p):
    r"""固定分身點數的範圍與角色模板一致，且機率參數不會產生模板不容許的角色。

    ┌─ 規範 V-03
    │ **模板一致。** 對每一個角色，$`1\le\ell_r\le\mu_r\le h_r`$且$`\sigma_r\ge0`$，$`h_r`$等於三個
    ┊ 權重向量的長度，$`\Theta(r,\lambda)\neq\varnothing`$對所有$`\lambda<h_r`$成立；$`\pi_r>0`$的角
    ┊ 色須有$`\Omega(r)\ne\varnothing`$；若$`\sigma_r=0`$，則$`\mu_r`$為整數。學生的第二固定分身點由
    ┊ G-04決定，因此$`\ell_{\text{ST}}=\mu_{\text{ST}}=2`$、$`\sigma_{\text{ST}}=0`$、
    ┊ $`h_{\text{ST}}=3`$。TE、NU、DC與CG必定隸屬一個班級或照顧單元，因此$`\ell_r\ge2`$。負責人必須
    ┊ 到場，機構住民則不外出，因此$`\pi_{\text{TE}}=\pi_{\text{CG}}=1`$、$`\pi_{\text{IN}}=0`$。此
    ┊ 外，機率參數不得產生表2所不容許的角色與場所：
    ┊ $`p^{\text{stu}}_a>0\Rightarrow a\in\Gamma(\text{ST})`$，
    ┊ $`p^{\text{emp}}_a>0\Rightarrow a\in\Gamma(\text{WK})\cap\Gamma(\text{FW})`$，
    ┊ $`p^{\text{ltc}}_a>0`$或$`p^{\text{jail}}_a>0\Rightarrow a\in\Gamma(\text{IN})`$，
    ┊ $`p^{\text{stu}}_a>0`$且$`q^{\text{lev}}_{a,\text{U}}>0\Rightarrow a\ge3`$，
    ┊ $`p^{\text{cram}}_{\text{K}}=p^{\text{cram}}_{\text{U}}=0`$，且學齡兒童（年齡組1與2）的就學機
    ┊ 率必須為1。
    └─
    """
    for r in range(NR):                                                           # 〈對每一個角色〉
        n = len(p.w_time[r])
        if not (1 <= p.f_lo[r] <= p.mu[r] <= p.f_hi[r] and p.sd[r] >= 0):         # 〈$1\le\ell_r\le\mu_r\le h_r$且$\sigma_r\ge0$〉
            return False
        if not p.f_hi[r] == n == len(p.w_energy[r]) == len(p.w_money[r]):         # 〈$h_r$等於三個權重向量的長度〉
            return False
        if any(not p.fixed_types(r, l) for l in range(n)):                        # 〈$\Theta(r,\lambda)\neq\varnothing$對所有$\lambda<h_r$成立〉
            return False
        if p.out_p[r] > 0 and not p.random_types(r):                              # 〈$\pi_r>0$的角色須有$\Omega(r)\ne\varnothing$〉
            return False
        if p.sd[r] == 0 and p.mu[r] != int(p.mu[r]):                              # 〈若$\sigma_r=0$，則$\mu_r$為整數〉
            return False
    if not (p.f_lo[ST] == p.mu[ST] == 2 and p.sd[ST] == 0 and p.f_hi[ST] == 3):   # 〈$\ell_{\text{ST}}=\mu_{\text{ST}}=2$、$\sigma_{\text{ST}}=0$、$h_{\text{ST}}=3$〉
        return False
    if any(p.f_lo[r] < 2 for r in (TE, NU, DC, CG)):                              # 〈TE、NU、DC與CG必定隸屬一個班級或照顧單元，因此$\ell_r\ge2$〉
        return False
    if not (p.out_p[TE] == p.out_p[CG] == 1 and p.out_p[IN] == 0):                # 〈$\pi_{\text{TE}}=\pi_{\text{CG}}=1$〉、〈$\pi_{\text{IN}}=0$〉
        return False
    if p.cram_p[0] or p.cram_p[4]:                                                # 〈$p^{\text{cram}}_{\text{K}}=p^{\text{cram}}_{\text{U}}=0$〉
        return False
    if any(q > 0 and a not in p.role_bands(IN) for v in (p.ltc_p, p.jail_p) for a, q in enumerate(v)):      # 〈$p^{\text{ltc}}_a>0$或$p^{\text{jail}}_a>0\Rightarrow a\in\Gamma(\text{IN})$〉
        return False
    if any(q > 0 and a < YOUTH and w[4] > 0 for a, (q, w) in enumerate(zip(p.stu_p, p.level_w))):      # 〈$p^{\text{stu}}_a>0$且$q^{\text{lev}}_{a,\text{U}}>0\Rightarrow a\ge3$〉
        return False
    if any(q > 0 and a not in p.role_bands(ST) for a, q in enumerate(p.stu_p)):   # 〈$p^{\text{stu}}_a>0\Rightarrow a\in\Gamma(\text{ST})$〉
        return False
    if any(q > 0 and not (a in p.role_bands(WK) and a in p.role_bands(FW)) for a, q in enumerate(p.emp_p)):      # 〈$p^{\text{emp}}_a>0\Rightarrow a\in\Gamma(\text{WK})\cap\Gamma(\text{FW})$〉
        return False
    return p.stu_p[1] == p.stu_p[2] == 1                                          # 〈學齡兒童（年齡組1與2）的就學機率必須為1〉


@spec("V-04")
def v04(p):
    r"""資源權重與預算的次序，使D-04的份額有定義、T-04成立，且外出者至少能預定造訪一處。

    ┌─ 規範 V-04
    │ **權重次序。** 所有時間權重為正整數，固定分身點的時間權重不小於$`w^{\text{R}}_0`$，
    ┊ $`w^{\text{R}}_d`$為正整數，$`q_d>0`$；體力與金錢的權重$`w_{1,r,\lambda},w_{2,r,\lambda}`$為非
    ┊ 負整數，其中根分身點的權重（$`\lambda=0`$）必須為正，否則只有家庭的人，其份額會是$`0/0`$；預算
    ┊ $`b_{d,r}`$為非負整數。此外，$`\ell_r=1`$且$`\pi_r>0`$的角色必須滿足$`k^{\max}(r,1)\ge1`$，否
    ┊ 則沒有固定去處而外出的人，連預定造訪一處都做不到。為使隨機分身點數可以列舉，
    ┊ $`k^{\max}(r,\ell_r)\le10^6`$。
    └─
    """
    from .structure import kmax                                                   # 延後匯入，避免兩個模組互相依賴
    other = (p.w_energy, p.w_money)
    if not (all(isinstance(x, int) and x > 0 for x in p.w_rand)                   # 〈$w^{\text{R}}_d$為正整數〉
            and all(q > 0 for q in p.q_min)):                                     # 〈$q_d>0$〉
        return False
    if not all(isinstance(w, int) and w >= p.w_rand[0] for r in range(NR) for w in p.w_time[r]):      # 〈固定分身點的時間權重不小於$w^{\text{R}}_0$〉
        return False
    if not all(isinstance(w, int) and w >= 0 for t in other for x in t for w in x):                  # 〈體力與金錢的權重$w_{1,r,\lambda},w_{2,r,\lambda}$為非負整數〉
        return False
    if not all(t[r][0] > 0 for t in other for r in range(NR)):                     # 〈根分身點的權重（$\lambda=0$）必須為正〉
        return False
    if not all(isinstance(b, int) and b >= 0 for b in (*p.bud_energy, *p.bud_money)):                # 〈預算$b_{d,r}$為非負整數〉
        return False
    return (all(kmax(p, r, p.f_lo[r]) <= 10 ** 6 for r in range(NR))              # 〈$k^{\max}(r,\ell_r)\le10^6$〉；由T-06，f更大時上限只會更小
            and all(kmax(p, r, 1) >= 1 for r in range(NR) if p.f_lo[r] == 1 and p.out_p[r] > 0))      # 〈$\ell_r=1$且$\pi_r>0$的角色必須滿足$k^{\max}(r,1)\ge1$〉


@spec("V-05")
def v05(p):
    r"""偏好依附核、容量、名額與級距合法，且指數不會使G-09、G-11與G-12的權重總和溢位或歸零；極小的個別權重仍可能為0，不影響抽樣。

    ┌─ 規範 V-05
    │ **核函數與容量合法。** $`\delta>0`$，$`\gamma\ge0`$，$`\alpha_r>0`$，$`\beta>0`$，
    ┊ $`c_L\ge1`$、$`c_u\ge1`$（每個班級與單元因此至少有1名成員），$`0<\nu\le10`$；
    ┊ $`1\le c_{\min}\le c_{\max}`$，$`g_{\text{D}}\ge0`$，$`\bar Q`$不小於最大部門規模；部門級距
    ┊ $`I_c`$為互斥、遞增且由正整數構成的區間。營業家庭方面，$`0\le\nu_{\text{W}}\le10`$且
    ┊ $`1\le\bar Q_{\text{H}}\le\bar Q`$；若$`\nu_{\text{W}}>0`$，則D-13的
    ┊ $`\Pr(X\le\bar Q_{\text{H}})\ge10^{-3}`$，以免遲遲產生不了可設在住家的部門。為使雙精度運算有
    ┊ 效，$`\sigma_r\le10^6`$；另令$`\bar n=\max\{c_{\max},\bar Q+g_{\text{D}}\}`$，則
    ┊ $`\delta^{\gamma}`$、$`(\bar n+\delta)^{\gamma}`$、$`c_{\min}^{-\beta}`$與$`2^{-\alpha_r}`$都
    ┊ 必須落在$`[10^{-300},10^{300}]`$之內。
    └─

    符號對照：
        big ↔ $\bar n$：隨機分身點可及的場所，其對外人數可能達到的最大值
        small ↔ $\Pr(X\le\bar Q_{\text{H}})$：部門可設在住家的機率
        expo：四種量的常用對數；直接計算次方可能溢位，故改以對數判定範圍
    """
    if not (p.delta > 0 and p.gamma >= 0 and min(p.alpha) > 0 and p.beta > 0      # 〈$\delta>0$，$\gamma\ge0$，$\alpha_r>0$，$\beta>0$〉
            and min(*p.class_size, *p.unit_size) >= 1 and 0 < p.venue_pc <= 10):      # 〈$c_L\ge1$〉、〈$c_u\ge1$〉、〈$0<\nu\le10$〉
        return False
    if not (1 <= p.c_min <= p.c_max and p.dept_guest >= 0):                       # 〈$1\le c_{\min}\le c_{\max}$，$g_{\text{D}}\ge0$〉
        return False
    prev = 0
    for lo, hi in p.team_rng:                                                     # 〈部門級距$I_c$為互斥、遞增且由正整數構成的區間〉
        if not prev < lo <= hi:
            return False
        prev = hi
    if p.q_cap < prev:                                                            # 〈$\bar Q$不小於最大部門規模〉
        return False
    if not (0 <= p.studio_pc <= 10 and 1 <= p.home_staff <= p.q_cap):             # 〈$0\le\nu_{\text{W}}\le10$且$1\le\bar Q_{\text{H}}\le\bar Q$〉
        return False
    each = [(w / (lo + hi) * 2 / (hi - lo + 1), lo, hi) for w, (lo, hi) in zip(p.team_w, p.team_rng)]      # D-13：級距內每一種規模的權重
    small = sum(q * max(0, min(hi, p.home_staff) - lo + 1) for q, lo, hi in each) / sum(q * (hi - lo + 1) for q, lo, hi in each)
    if p.studio_pc > 0 and small < 1e-3:                                          # 〈若$\nu_{\text{W}}>0$，則D-13的$\Pr(X\le\bar Q_{\text{H}})\ge10^{-3}$〉
        return False
    big = max(p.c_max, p.q_cap + p.dept_guest)                                    # 〈$\bar n=\max\{c_{\max},\bar Q+g_{\text{D}}\}$〉
    expo = [p.gamma * math.log10(p.delta), p.gamma * math.log10(big + p.delta),
            -p.beta * math.log10(p.c_min), *(-a * math.log10(2) for a in p.alpha)]
    return max(p.sd) <= 1e6 and all(-300 <= x <= 300 for x in expo)      # 〈$\sigma_r\le10^6$〉；〈都必須落在$[10^{-300},10^{300}]$之內〉


VALIDITY = {"V-01": v01, "V-02": v02, "V-03": v03, "V-04": v04, "V-05": v05}


def violations(p):
    """不成立的條號。先判定V-01；維度或型別不正確時其餘條件沒有意義，因此只回報V-01（README第3.5節）。"""
    return ["V-01"] if not v01(p) else [k for k, f in VALIDITY.items() if not f(p)]


def validate(p):
    """參數不合法時拋出ValueError；生成程序的第一道關卡。"""
    bad = violations(p)
    if bad:
        raise ValueError(f"參數不合法：{bad}")


def param_values(p):
    """{欄位名稱: 值}，供存檔與規範比對使用。"""
    return {f.name: getattr(p, f.name) for f in fields(p)}
