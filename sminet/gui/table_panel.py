"""摘要表分頁：角色摘要表與場所型別摘要表，可分別匯出CSV。"""
from __future__ import annotations
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton, QTableWidget, QVBoxLayout, QWidget
from ..charts.summary import place_table, role_table
from .chart_panel import fill

TABLES = (("role", "角色摘要表", role_table, 2), ("place", "場所型別摘要表", place_table, 3))      # (代號, 標題, 計算函式, 所占高度的比例)


class TablePanel(QWidget):
    """摘要表分頁。兩張表由charts.summary計算，本類別只負責顯示與匯出；分頁未顯示時不計算。"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.session, self.dirty, self.frames, self.tables = None, False, {}, {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)
        for key, title, _, share in TABLES:
            t, b = QLabel(title), QPushButton("匯出CSV…")
            t.setObjectName("section")
            b.clicked.connect(lambda _=False, k=key: self.export_dialog(k))
            head = QHBoxLayout()
            head.addWidget(t)
            head.addStretch(1)
            head.addWidget(b)
            q = QTableWidget(editTriggers=QTableWidget.EditTrigger.NoEditTriggers)
            q.verticalHeader().hide()
            q.setAlternatingRowColors(True)
            q.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            lay.addLayout(head)
            lay.addWidget(q, share)
            self.tables[key] = q

    def set_session(self, session, theme=None):
        """更換網絡；分頁未顯示時只做記號，等到顯示時才計算。表格不含顏色，更換外觀時不必重算。"""
        if session is not self.session:
            self.session, self.dirty = session, True
        if self.isVisible():
            self.refresh()

    def showEvent(self, e):
        """切換到本分頁時，補做延後的計算。"""
        super().showEvent(e)
        self.refresh()

    def refresh(self):
        """只有分頁顯示且網絡已更換時才重新計算並填入兩張表。"""
        if not (self.dirty and self.session):
            return
        for key, _, make, _ in TABLES:
            self.frames[key] = make(self.session)
            fill(self.tables[key], self.frames[key])
        self.dirty = False

    def export(self, key, path):
        """將一張表存為CSV。採用帶有位元組順序記號的UTF-8編碼，試算表軟體才能正確顯示中文。"""
        self.frames[key].to_csv(path, index=False, encoding="utf-8-sig")

    def export_dialog(self, key):
        """選擇檔名並匯出一張表；尚未生成網絡或無法寫入時說明原因。"""
        if key not in self.frames:
            QMessageBox.information(self, "匯出CSV", "請先生成網絡。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "匯出CSV", f"sminet_{key}_summary.csv", "CSV (*.csv)")
        if path:
            try:
                self.export(key, path)
            except OSError as e:
                QMessageBox.warning(self, "無法寫入", str(e))
