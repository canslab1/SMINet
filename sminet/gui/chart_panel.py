"""圖表分頁：matplotlib畫布、滑鼠提示與可切換的數據表。"""
from __future__ import annotations
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QToolTip, QVBoxLayout, QWidget)
from ..charts import draw_page

MAX_ROWS = 2000


def cell(v):
    """將一個儲存格的值轉為顯示文字。"""
    if isinstance(v, (float, np.floating)):
        return "—" if np.isnan(v) else f"{v:.4g}" if abs(v) < 1000 else f"{v:,.0f}"
    return f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)


def fill(table, df):
    """將DataFrame填入QTableWidget；超過MAX_ROWS列時只顯示前段。"""
    df = df.head(MAX_ROWS)
    table.clear()
    table.setRowCount(len(df))
    table.setColumnCount(df.shape[1])
    table.setHorizontalHeaderLabels([str(c) for c in df.columns])
    for j, c in enumerate(df.columns):
        for i, v in enumerate(df[c].tolist()):
            it = QTableWidgetItem(cell(v))
            if isinstance(v, (int, float)):
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(i, j, it)
    table.resizeColumnsToContents()


class ChartPanel(QWidget):
    """一頁驗證圖表。圖由charts.draw_page繪製，本類別只處理顯示、提示與匯出。"""
    def __init__(self, page, parent=None):
        super().__init__(parent)
        self.page, self.session, self.theme, self.panels, self.dirty = page, None, None, [], False
        self.figure = Figure(figsize=(11, 7.6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumSize(720, 520)
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self.canvas.mpl_connect("axes_leave_event", lambda _: QToolTip.hideText())
        self.toggle = QPushButton("顯示數據表", checkable=True)
        self.which = QComboBox(visible=False)
        self.note = QLabel("將游標移到圖上可讀取數值")
        self.note.setObjectName("hint")
        save = QPushButton("匯出圖檔…")
        save.clicked.connect(self.export_dialog)
        bar = QHBoxLayout()
        bar.addWidget(self.note, 1)
        bar.addWidget(self.which)
        bar.addWidget(self.toggle)
        bar.addWidget(save)
        self.table = QTableWidget(editTriggers=QTableWidget.EditTrigger.NoEditTriggers, visible=False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.canvas)
        split.addWidget(self.table)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addLayout(bar)
        lay.addWidget(split, 1)
        self.toggle.toggled.connect(self._toggle)
        self.which.currentIndexChanged.connect(self._table)

    def set_session(self, session, theme):
        """更換網絡或外觀；分頁未顯示時只做記號，等到顯示時才重繪。"""
        self.session, self.theme, self.dirty = session, theme, True
        if self.isVisible():
            self.refresh()

    def showEvent(self, e):
        """切換到本分頁時，補做延後的重繪。"""
        super().showEvent(e)
        self.refresh()

    def refresh(self):
        """只有分頁顯示且資料已更新時才重繪。"""
        if not (self.dirty and self.session):
            return
        self.panels = draw_page(self.figure, self.page, self.session, self.theme)
        self.canvas.draw_idle()
        self.dirty = False
        i = max(0, self.which.currentIndex())
        self.which.blockSignals(True)
        self.which.clear()
        self.which.addItems([p.title for p in self.panels])
        self.which.setCurrentIndex(min(i, len(self.panels) - 1))
        self.which.blockSignals(False)
        self._table()

    def _toggle(self, on):
        """顯示或隱藏數據表。"""
        self.table.setVisible(on)
        self.which.setVisible(on)
        self.toggle.setText("隱藏數據表" if on else "顯示數據表")
        self._table()

    def _table(self):
        """將目前所選圖表的數據填入表格。"""
        if self.toggle.isChecked() and self.panels:
            fill(self.table, self.panels[self.which.currentIndex()].table)

    def nearest(self, event, reach=14):
        """回傳最接近游標（reach像素內）的提示文字。"""
        for p in self.panels:
            if p.ax is not event.inaxes:
                continue
            best = (reach, None)
            for x, y, text in p.points:
                xy = p.ax.transData.transform(np.column_stack([np.asarray(x, float), np.asarray(y, float)]))
                d = np.hypot(xy[:, 0] - event.x, xy[:, 1] - event.y)
                if len(d) and np.isfinite(d).any():
                    j = int(np.nanargmin(d))
                    if d[j] < best[0]:
                        best = (d[j], text[j])
            return best[1]
        return None

    def _hover(self, event):
        """游標移動時顯示最近一點的數值。"""
        t = self.nearest(event) if event.inaxes else None
        QToolTip.showText(QCursor.pos(), t, self.canvas) if t else QToolTip.hideText()

    def export_dialog(self):
        """選擇檔名並匯出目前這一頁。"""
        if not self.panels:
            QMessageBox.information(self, "匯出圖檔", "請先生成網絡。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "匯出圖檔", f"sminet_{self.page}.png", "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            self.figure.savefig(path, dpi=200, facecolor=self.theme.surface)
