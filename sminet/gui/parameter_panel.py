"""左側參數面板：編輯常用參數，並即時檢查V-01至V-05。"""
from __future__ import annotations
import random
from dataclasses import replace
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QProgressBar, QPushButton,
                               QScrollArea, QSpinBox, QToolButton, QVBoxLayout, QWidget)
from ..core.params import CH, EL, FW, HM, OW, Params, SE, ST, TE, WK, violations

RULE = {"V-01": "陣列長度、數值型別、機率或權重不合法", "V-02": "每一個可能的容量都須有對應的場所型別",
        "V-03": "固定分身點數、外出率或機率與角色模板不一致", "V-04": "資源權重與預算的次序不合法",
        "V-05": "δ、指數與容量界限須為合法正值，最小容量不大於最大容量，且指數不可過大"}


def _put(v, i, x):
    """將v的第i項換成x，回傳新的tuple。"""
    return tuple(x if j == i else y for j, y in enumerate(v))


def _many(v, idx, x):
    """將v中索引屬於idx的各項換成x，回傳新的tuple。"""
    return tuple(x if j in idx else y for j, y in enumerate(v))


# (分組, 標籤, 說明, 下限, 上限, 步進, 小數位, 讀取, 寫入)
FIELDS = [
    ("當天外出率", "上班族與業務員", "out_p：交通部調查，就業者2022年85.4%、2020年87.3%", 0, 1, 0.01, 3, lambda p: p.out_p[WK], lambda p, x: replace(p, out_p=_many(p.out_p, (WK, FW), x))),
    ("當天外出率", "學生（15歲以上）", "out_p：交通部調查，2022年76.5%、2020年83.8%", 0, 1, 0.01, 3, lambda p: p.out_p[ST], lambda p, x: replace(p, out_p=_put(p.out_p, ST, x))),
    ("當天外出率", "居家成人、經營者", "out_p：交通部調查，料理家事與未就業者；自家經營者假設相同", 0, 1, 0.01, 3, lambda p: p.out_p[HM], lambda p, x: replace(p, out_p=_many(p.out_p, (HM, OW), x))),
    ("當天外出率", "長者（含獨居）", "out_p：交通部調查，退休人員", 0, 1, 0.01, 3, lambda p: p.out_p[EL], lambda p, x: replace(p, out_p=_many(p.out_p, (EL, SE), x))),
    ("當天外出率", "居家幼兒", "out_p：無調查，假設與料理家事者相同", 0, 1, 0.01, 3, lambda p: p.out_p[CH], lambda p, x: replace(p, out_p=_put(p.out_p, CH, x))),
    ("固定分身點", "上班族平均數 μ", "mu：離散化截斷常態的平均參數", 1, 3, 0.1, 2, lambda p: p.mu[WK], lambda p, x: replace(p, mu=_put(p.mu, WK, x))),
    ("固定分身點", "上班族標準差 σ", "sd：須大於0", 0.05, 3, 0.05, 2, lambda p: p.sd[WK], lambda p, x: replace(p, sd=_put(p.sd, WK, x))),
    ("固定分身點", "教師平均數 μ", "mu：教師至少有家庭與班級，故不小於2", 2, 3, 0.1, 2, lambda p: p.mu[TE], lambda p, x: replace(p, mu=_put(p.mu, TE, x))),
    ("造訪場所數與選擇", "冪次指數 α（業務員）", "alpha：造訪場所數的冪次指數，愈小則多重造訪者愈多", 0.1, 5, 0.1, 2, lambda p: p.alpha[FW], lambda p, x: replace(p, alpha=_put(p.alpha, FW, x))),
    ("造訪場所數與選擇", "冪次指數 α（其他）", "alpha：其餘12個角色共用", 0.1, 5, 0.1, 2, lambda p: p.alpha[WK],
     lambda p, x: replace(p, alpha=tuple(a if j == FW else x for j, a in enumerate(p.alpha)))),
    ("造訪場所數與選擇", "偏好依附 γ", "gamma：0為隨機選擇，1為線性富者益富", 0, 3, 0.1, 2, lambda p: p.gamma, lambda p, x: replace(p, gamma=x)),
    ("造訪場所數與選擇", "空店吸引力 δ", "delta：須大於0，否則空場所永遠無人造訪", 0, 20, 0.5, 2, lambda p: p.delta, lambda p, x: replace(p, delta=x)),
    ("開放場所", "每人場所數 ν", "venue_pc：開放場所數除以人口；依普查為0.023至0.026", 0.005, 0.5, 0.005, 3, lambda p: p.venue_pc, lambda p, x: replace(p, venue_pc=x)),
    ("開放場所", "容量指數 β", "beta：愈大則小型場所愈多", 0.1, 5, 0.1, 2, lambda p: p.beta, lambda p, x: replace(p, beta=x)),
    ("開放場所", "最小容量", "c_min：一日容納人數下限（V-02要求不小於10）", 1, 1000, 5, 0, lambda p: p.c_min, lambda p, x: replace(p, c_min=int(x))),
    ("開放場所", "最大容量", "c_max：一日容納人數的cut-off（V-02要求不大於1,000）", 10, 5000, 50, 0, lambda p: p.c_max, lambda p, x: replace(p, c_max=int(x))),
    ("居住、托育與課後班", "大專住宿比率", "dorm_p：宿舍與校外租屋；教育部113學年度合計46.7%，只計校內為25.3%", 0, 1, 0.01, 3, lambda p: p.dorm_p, lambda p, x: replace(p, dorm_p=x)),
    ("居住、托育與課後班", "國小安親班", "cram_p：衛福部2014年調查53.0%", 0, 1, 0.01, 3, lambda p: p.cram_p[1], lambda p, x: replace(p, cram_p=_put(p.cram_p, 1, x))),
    ("居住、托育與課後班", "國中補習班", "cram_p：參加率59.6%、每週3.6天，換算為平日42.9%", 0, 1, 0.01, 3, lambda p: p.cram_p[2], lambda p, x: replace(p, cram_p=_put(p.cram_p, 2, x))),
    ("居住、托育與課後班", "高中職補習班", "cram_p：參加率32.6%、每週2.4天，換算為平日15.6%，即外出者的19.6%", 0, 1, 0.01, 3, lambda p: p.cram_p[3], lambda p, x: replace(p, cram_p=_put(p.cram_p, 3, x))),
    ("居住、托育與課後班", "長者住長照機構", "ltc_p：65歲以上，由衛福部2024年底床數與使用率換算", 0, 0.5, 0.005, 4, lambda p: p.ltc_p[13], lambda p, x: replace(p, ltc_p=_put(p.ltc_p, 13, x))),
    ("居住、托育與課後班", "長者用日照中心", "daycare_p：未就業且與人同住的長者", 0, 0.5, 0.005, 4, lambda p: p.daycare_p, lambda p, x: replace(p, daycare_p=x)),
    ("營業家庭", "家庭商店比率 η", "home_shop_p：開放場所中設在住家者的比率；依普查換算為19.6%", 0, 1, 0.05, 3, lambda p: p.home_shop_p, lambda p, x: replace(p, home_shop_p=x)),
    ("營業家庭", "每人工作室數", "studio_pc：居家工作室數除以人口；依普查換算為0.008", 0, 0.1, 0.001, 4, lambda p: p.studio_pc, lambda p, x: replace(p, studio_pc=x)),
    ("營業家庭", "職位數上限", "home_staff：可設在住家的營業場所最多幾個職位；普查級距為未滿5人", 1, 29, 1, 0, lambda p: p.home_staff, lambda p, x: replace(p, home_staff=int(x))),
    ("營業家庭", "幼兒由保母照顧", "sitter_p：未就學幼兒由保母居家托育的比率；衛福部2024年底", 0, 0.8, 0.01, 3, lambda p: p.sitter_p, lambda p, x: replace(p, sitter_p=x)),
    ("人口", "長者獨居比率 χ", "solo_elder：65歲以上獨居比率", 0, 1, 0.01, 3, lambda p: p.solo_elder, lambda p, x: replace(p, solo_elder=x)),
    ("人口", "業務員比率 φ", "fw_share：就業者中外勤業務員的比率", 0, 1, 0.01, 3, lambda p: p.fw_share, lambda p, x: replace(p, fw_share=x)),
]


class ParameterPanel(QWidget):
    """參數面板。可編輯的參數列於FIELDS；其餘參數沿用base，不會遺失。"""
    run_requested = Signal(object, int, int)
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.base = Params()
        self.boxes = []
        self.population = QSpinBox(minimum=50, maximum=100_000, singleStep=500, value=10_000, groupSeparatorShown=True)
        self.population.setToolTip("建議10,000人以上；人口過少時場所也少，部分隨機分身點可能找不到可去的場所")
        self.seed = QSpinBox(minimum=0, maximum=2_147_483_647, value=1)
        dice = QToolButton(text="隨機", toolTip="隨機選一個種子")
        dice.clicked.connect(lambda: self.seed.setValue(random.randrange(1, 1_000_000)))
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.seed, 1)
        row.addWidget(dice)
        inner = QWidget()
        col = QVBoxLayout(inner)
        col.setContentsMargins(4, 4, 4, 4)
        form = self._form(col, "模擬設定")
        form.addRow("人口數 N", self.population)
        form.addRow("亂數種子", row)
        forms = {}
        for group, label, tip, lo, hi, step, dec, get, put in FIELDS:
            f = forms.get(group) or forms.setdefault(group, self._form(col, group))
            b = QDoubleSpinBox(minimum=lo, maximum=hi, singleStep=step, decimals=dec, value=get(self.base))
            b.setToolTip(tip)
            b.valueChanged.connect(self.revalidate)
            f.addRow(label, b)
            self.boxes.append((b, get, put))
        reset = QPushButton("恢復預設值")
        reset.clicked.connect(lambda: self.set_params(Params()))
        col.addWidget(reset)
        col.addStretch(1)
        area = QScrollArea(widgetResizable=True, frameShape=QScrollArea.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(inner)
        self.message = QLabel(wordWrap=True)
        self.message.setObjectName("validity")
        self.button = QPushButton("生成網絡")
        self.button.setObjectName("primary")
        self.button.setDefault(True)
        self.button.clicked.connect(self._clicked)
        self.bar = QProgressBar(textVisible=True, visible=False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 4, 8)
        lay.addWidget(area, 1)
        lay.addWidget(self.message)
        lay.addWidget(self.bar)
        lay.addWidget(self.button)
        self.setMinimumWidth(290)
        self.busy = False
        self.revalidate()

    @staticmethod
    def _form(col, title):
        """在col中新增一個標題為title的群組。"""
        g = QGroupBox(title)
        f = QFormLayout(g)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        f.setVerticalSpacing(5)
        col.addWidget(g)
        return f

    def params(self):
        """由面板目前的數值組成Params。"""
        p = self.base
        for b, _, put in self.boxes:
            v = b.value()
            p = put(p, int(v) if b.decimals() == 0 else round(v, b.decimals()))
        return p

    def set_params(self, p):
        """載入一組參數；面板上未列出的參數保留在base中。"""
        self.base = p
        for b, get, _ in self.boxes:
            b.blockSignals(True)
            b.setValue(get(p))
            b.blockSignals(False)
        self.revalidate()

    def revalidate(self):
        """檢查V-01至V-05並顯示結果；不合法時停用生成按鈕。回傳是否合法。"""
        p = self.params()
        bad = violations(p)
        self.message.setText("✓ 參數符合V-01至V-05" if not bad else "\n".join(f"✗ {k}：{RULE[k]}" for k in bad))
        self.message.setProperty("bad", bool(bad))
        self.message.style().unpolish(self.message)
        self.message.style().polish(self.message)
        self.button.setEnabled(self.busy or not bad)
        return not bad

    def _clicked(self):
        """執行中則要求中止，否則在參數合法時要求生成。"""
        if self.busy:
            self.cancel_requested.emit()
        elif self.revalidate():
            self.run_requested.emit(self.params(), self.population.value(), self.seed.value())

    def set_busy(self, on):
        """切換執行中與閒置兩種狀態。"""
        self.busy = on
        self.bar.setVisible(on)
        self.bar.setValue(0)
        self.button.setText("中止" if on else "生成網絡")
        self.revalidate()

    def show_progress(self, value, text):
        """更新進度條；value為百分比，text為階段名稱。"""
        self.bar.setValue(value)
        self.bar.setFormat(f"{text}　%p%")
