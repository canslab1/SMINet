"""政策情境分頁：勾選公共衛生政策並設定參數，按下按鈕後在背景計算，比較各項政策單獨實施與同時實施時的接觸結構。"""
from __future__ import annotations
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSpinBox,
                               QSplitter, QStackedWidget, QTableWidget, QVBoxLayout, QWidget)
from ..charts.figures import POLICY
from ..charts.policy import ALL, DEFAULT, POLICIES, evaluate, numbered
from .chart_panel import ChartPanel, fill
from .worker import TaskThread

IDLE = "勾選政策並設定參數後，按「計算」比較接觸結構的前後差異。"
GROUPS = {"場所": "場所層級", "個人": "個人層級"}


def shown(table):
    """比較表的顯示版本：情境加上與圖表相同的編號，比例與減幅以百分比表示，人數與人次取整數；原表不變。"""
    out = table.copy()
    out["情境"] = numbered(table)
    for c in out.columns:
        if "比例" in c or "減幅" in c:
            out[c] = [f"{v:.1%}" for v in out[c]]
        elif c in ("受影響的人數", "取消的人次", "接觸對數"):
            out[c] = [f"{v:,.0f}" for v in out[c]]
    return out


class PolicyPanel(QWidget):
    """政策情境分頁。政策的作法與指標由charts.policy計算，本類別只負責選擇政策、啟動、回報進度、中止與呈現。

    計算不在生成網絡時執行。每按一次「計算」，就以目前勾選的政策重新比較；更換網絡後先前的結果作廢。
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = self.theme = self.thread_ = None
        self.running, self.table = False, None
        self.checks, self.values = {}, {}
        form = QGridLayout()
        form.setContentsMargins(4, 4, 4, 4)
        form.setVerticalSpacing(5)
        row = 0
        for group, title in GROUPS.items():
            head = QLabel(title)
            head.setObjectName("section")
            form.addWidget(head, row, 0, 1, 2)
            row += 1
            for p in (q for q in POLICIES if q.group == group):
                box = QCheckBox(p.name, checked=p.key in DEFAULT)
                spin = QSpinBox(minimum=0 if p.percent else 1, maximum=100 if p.percent else 100000, singleStep=5 if p.percent and p.default >= 0.05 else 1 if p.percent else 10,
                                value=round(100 * p.default) if p.percent else round(p.default), suffix=" %" if p.percent else " 人")
                for x in (box, spin):
                    x.setToolTip(f"{p.note}\n參數：{p.label}")
                form.addWidget(box, row, 0)
                form.addWidget(spin, row, 1)
                self.checks[p.key], self.values[p.key] = box, spin
                row += 1
        form.setRowStretch(row, 1)
        inner = QWidget()
        inner.setLayout(form)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(inner)
        self.together = QCheckBox("另外計算各項同時實施的結果", checked=True)
        self.all, self.none, self.go = QPushButton("全選"), QPushButton("全不選"), QPushButton("計算")
        self.go.setObjectName("primary")
        self.bar = QProgressBar(visible=False)
        self.stop_button = QPushButton("中止", visible=False)
        pick = QHBoxLayout()
        pick.addWidget(self.all)
        pick.addWidget(self.none)
        left = QVBoxLayout()
        left.addWidget(scroll, 1)
        left.addLayout(pick)
        left.addWidget(self.together)
        left.addWidget(self.go)
        left.addWidget(self.bar)
        left.addWidget(self.stop_button)
        side = QWidget()
        side.setLayout(left)
        side.setMinimumWidth(270)
        side.setMaximumWidth(330)
        self.note = QLabel("生成網絡後，才能比較政策。")
        self.note.setObjectName("hint")
        self.blank = QLabel(IDLE, alignment=Qt.AlignmentFlag.AlignCenter)
        self.blank.setObjectName("hint")
        self.chart = ChartPanel(POLICY)
        self.chart.canvas.setMinimumSize(640, 380)         # 下方還要放比較表，圖表區的最小高度因此比其他圖表頁小
        self.grid = QTableWidget(editTriggers=QTableWidget.EditTrigger.NoEditTriggers)
        self.grid.verticalHeader().hide()
        self.grid.setAlternatingRowColors(True)
        self.grid.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        save = QPushButton("匯出CSV…")
        save.clicked.connect(self.export_dialog)
        title = QLabel("比較表")
        title.setObjectName("section")
        head = QHBoxLayout()
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(save)
        lower = QWidget()
        low = QVBoxLayout(lower)
        low.setContentsMargins(8, 0, 8, 0)
        low.addLayout(head)
        low.addWidget(self.grid, 1)
        self.result = QSplitter(Qt.Orientation.Vertical)
        self.result.addWidget(self.chart)
        self.result.addWidget(lower)
        self.result.setStretchFactor(0, 3)
        self.result.setStretchFactor(1, 1)
        self.result.setSizes([610, 230])
        self.result.setChildrenCollapsible(False)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.blank)
        self.stack.addWidget(self.result)
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(self.note)
        right.addWidget(self.stack, 1)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addWidget(side)
        lay.addLayout(right, 1)
        self.all.clicked.connect(lambda: self._tick(True))
        self.none.clicked.connect(lambda: self._tick(False))
        self.go.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.cancel)
        self._state()

    def _tick(self, on):
        """全部勾選或全部取消。"""
        for box in self.checks.values():
            box.setChecked(on)

    def choice(self):
        """目前勾選的政策與參數：{代號: 參數值}，百分比換算為0至1。"""
        return {p.key: self.values[p.key].value() / 100 if p.percent else self.values[p.key].value() for p in POLICIES if self.checks[p.key].isChecked()}

    def set_session(self, session, theme):
        """更換網絡或外觀。更換網絡時放棄進行中的計算與先前的結果；只換外觀時重繪已有的結果。"""
        if session is not self.session:
            self.cancel()
            self.running, self.table = False, None         # 進行中的計算屬於舊的網絡，完成時不再採用
            self.stack.setCurrentWidget(self.blank)
        self.session, self.theme = session, theme
        if self.table is not None:
            self.chart.set_session(session, theme)
        self._state()

    def start(self):
        """按下「計算」：以目前勾選的政策在背景比較。沒有網絡、正在計算或沒有勾選任何政策時不執行。"""
        choice = self.choice()
        if self.session is None or self.running:
            return
        if not choice:
            self.note.setText("請至少勾選一項政策。")
            return
        session, combine = self.session, self.together.isChecked()
        self.running = True
        self.thread_ = TaskThread(lambda progress: evaluate(session, choice, combine, progress), self)
        self.thread_.progressed.connect(self.bar.setValue)
        self.thread_.succeeded.connect(lambda: self._finished(session))
        self.thread_.failed.connect(lambda text: self._failed(session, text))
        self.bar.setValue(0)
        self._state()
        self.thread_.start()

    def cancel(self):
        """要求中止進行中的計算；於下一次回報進度時生效。"""
        if self.thread_ and self.thread_.isRunning():
            self.thread_.cancel()

    def stop(self):
        """中止並等待背景執行緒結束；關閉視窗前呼叫。"""
        self.cancel()
        if self.thread_:
            self.thread_.wait()

    def _finished(self, session):
        """計算完成：顯示圖表與比較表。網絡已更換時，這份結果屬於舊的網絡，不採用。"""
        if session is not self.session or not self.running:
            return
        self.running = False
        self.table = session.__dict__["_derived"][POLICY][0]
        fill(self.grid, shown(self.table))
        for r in range(self.grid.rowCount()):             # 第一欄是情境的名稱，其餘各欄都是數值，靠右對齊
            for c in range(1, self.grid.columnCount()):
                self.grid.item(r, c).setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.chart.set_session(session, self.theme)
        self.stack.setCurrentWidget(self.result)
        self._state()

    def _failed(self, session, text):
        """計算中止或失敗：恢復按鈕，保留先前的結果；text為空字串代表使用者中止，否則顯示原因。"""
        if session is not self.session or not self.running:
            return
        self.running = False
        self._state()
        if text:
            QMessageBox.warning(self, "無法完成", text)

    def _state(self):
        """依目前的狀態設定按鈕、進度條與提示文字。"""
        ready = self.session is not None and not self.running
        self.go.setEnabled(ready)
        self.bar.setVisible(self.running)
        self.stop_button.setVisible(self.running)
        self.note.setText("生成網絡後，才能比較政策。" if self.session is None else "正在計算…" if self.running else
                          IDLE if self.table is None else ("各項政策單獨實施時的結果；最後一列為同時實施。" if self.table["情境"].iloc[-1] == ALL else "各項政策單獨實施時的結果。")
                          + "有隨機成分的政策是數次重複的平均；圖中的數字是情境的編號，與比較表相同。")

    def export(self, path):
        """將比較表（未取整的數值）存為CSV；採用帶有位元組順序記號的UTF-8編碼，試算表軟體才能正確顯示中文。"""
        self.table.to_csv(path, index=False, encoding="utf-8-sig")

    def export_dialog(self):
        """選擇檔名並匯出比較表；尚未計算或無法寫入時說明原因。"""
        if self.table is None:
            QMessageBox.information(self, "匯出CSV", "請先按「計算」。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "匯出CSV", "sminet_policy.csv", "CSV (*.csv)")
        if path:
            try:
                self.export(path)
            except OSError as e:
                QMessageBox.warning(self, "無法寫入", str(e))
