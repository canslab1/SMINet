"""驗證總表：公理、適合度檢定、參數回復與網絡指標；以及上方的指標列。"""
from __future__ import annotations
import math
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from ..analysis.goodness import LABEL, NAMES
from ..core.params import IN

AXIOM = {"A-01": "唯一根", "A-02": "標籤單射", "A-03": "根指向居住場所", "A-04": "固定型別", "A-05": "固定標籤連續", "A-06": "固定數範圍",
         "A-07": "隨機型別", "A-08": "隨機序號", "A-09": "固定名額", "A-10": "容量合法", "A-11": "居住滿額", "A-12": "家庭有成人",
         "A-13": "負責人唯一", "A-14": "角色一致", "A-15": "資源截斷", "A-16": "一日容量", "A-17": "外出一致", "A-18": "營業家庭"}


def num(v):
    """將數值轉為顯示文字；NaN顯示為破折號。"""
    if isinstance(v, int):
        return f"{v:,}"
    return "—" if math.isnan(v) else f"{v:,.4f}" if abs(v) < 100 else f"{v:,.0f}"


class SummaryPanel(QWidget):
    """驗證總表。判定結果取自Session，本類別只負責呈現。"""
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QGridLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)
        self.tables = {}
        spec = (("axioms", "公理A-01至A-18", ("條號", "內容", "結果"), 0, 0, 3, 1),
                ("fit", "適合度檢定（卡方）", ("對象", "條號", "p值", "判讀"), 0, 1, 1, 1),
                ("est", "由生成資料反推參數", ("參數", "估計值", "標準誤", "設定值", "z", "判讀"), 1, 1, 1, 1),
                ("topo", "網絡指標", ("指標", "數值"), 2, 1, 1, 1))
        for key, title, head, r, c, rs, cs in spec:
            box = QVBoxLayout()
            t = QLabel(title)
            t.setObjectName("section")
            q = QTableWidget(0, len(head), editTriggers=QTableWidget.EditTrigger.NoEditTriggers)
            q.setHorizontalHeaderLabels(head)
            q.verticalHeader().hide()
            q.setAlternatingRowColors(True)
            q.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            q.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            box.addWidget(t)
            box.addWidget(q)
            lay.addLayout(box, r, c, rs, cs)
            self.tables[key] = q
        lay.setColumnStretch(0, 2)
        lay.setColumnStretch(1, 3)

    def _fill(self, key, rows):
        """將rows填入指定的表；儲存格可為文字或(文字, 顏色)。"""
        q = self.tables[key]
        q.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                text, color = v if isinstance(v, tuple) else (v, None)
                it = QTableWidgetItem(text)
                if color:
                    it.setForeground(QColor(color))
                q.setItem(i, j, it)

    def set_session(self, s, t):
        """更新四張表。適合度以Bonferroni門檻判讀，參數回復以|z|<3.29判讀。"""
        good, bad = (lambda x: (f"✓ {x}", None)), (lambda x: (f"✗ {x}", t.critical))
        self._fill("axioms", [(k, AXIOM[k], good("成立") if v else ("未定義", t.ink2) if v is None else bad("違反")) for k, v in s.axioms.items()])
        n = sum(not math.isnan(v) for v in s.pvalues.values())
        thr = 0.01 / max(1, n)
        self._fill("fit", [(LABEL.get(k, k), NAMES[k], num(v), ("樣本不足", t.ink2) if math.isnan(v) else good("相符") if v > thr else bad("偏離"))
                           for k, v in s.pvalues.items()])
        self.tables["fit"].setToolTip(f"判讀門檻為0.01/{n}={thr:.2g}（Bonferroni校正）")
        rows = []
        for k, (a, e, x) in s.estimates.items():
            z = (a - x) / e if e and not math.isnan(e) else math.nan
            rows.append((k, f"{a:.4f}", num(e), f"{x:g}", "—" if math.isnan(z) else f"{z:+.2f}", ("無法判讀", t.ink2) if math.isnan(z) else good("相符") if abs(z) < 3.29 else bad("偏離")))
        self._fill("est", rows)
        self._fill("topo", [(k, num(v)) for k, v in s.topology.items()])


class Tiles(QWidget):
    """上方指標列。"""
    KEYS = ("人口", "場所", "分身點", "外出率（15歲以上）", "未實現造訪", "平均接觸度", "平均群聚係數", "平均路徑長度", "公理成立")

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 0)
        self.value = {}
        for k in self.KEYS:
            f = QFrame()
            f.setObjectName("tile")
            v = QVBoxLayout(f)
            v.setContentsMargins(10, 6, 10, 6)
            v.setSpacing(0)
            a, b = QLabel(k), QLabel("—")
            a.setObjectName("tileLabel")
            b.setObjectName("tileValue")
            v.addWidget(a)
            v.addWidget(b)
            lay.addWidget(f, 1)
            self.value[k] = b

    def set_session(self, s):
        """更新各項指標。"""
        w, ok = s.world, sum(v is True for v in s.axioms.values())
        adult = (w.g >= 3) & (w.r != IN)
        for k, v in zip(self.KEYS, (f"{w.N:,}", f"{w.M:,}", f"{len(w.mi):,}", f"{w.o[adult].mean():.1%}" if adult.any() else "—", f"{s.lost:,}", f"{s.degree.mean():.1f}",
                                    f"{s.topology['接觸圖平均群聚係數（抽樣）']:.3f}", f"{s.topology['接觸圖平均路徑長度（抽樣）']:.2f}", f"{ok}／{len(s.axioms)}")):
            self.value[k].setText(v)
