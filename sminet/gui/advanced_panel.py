"""進階分析分頁：k-核分解與移除節點分析。兩項分析都不在生成網絡時執行，使用者按下按鈕才在背景計算，完成後顯示圖表與摘要。"""
from __future__ import annotations
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton, QSplitter, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget
from ..charts.advanced import core_summary, cores, removal, removal_summary
from ..charts.figures import EXTRA
from .chart_panel import ChartPanel, cell
from .worker import TaskThread

WORK = {"cores": (cores, core_summary), "removal": (removal, removal_summary)}      # 各項分析的(計算函式, 摘要函式)；代號與charts.figures的EXTRA相同
IDLE = "按上方的按鈕開始分析；結果會保留到下一次生成網絡為止。"


def shown(v, column, row):
    """摘要表一格的顯示文字。欄名或該列的項目名稱含有「比例」或「最大分量」者以百分比顯示；沒有數值表示在計算的範圍內沒有達到。"""
    if isinstance(v, float) and any(k in f"{column}{row}" for k in ("比例", "最大分量")):
        return "範圍內未達" if v != v else f"{v:.1%}"
    return cell(v)


def html(table, notes, t):
    """將摘要表與說明文字轉為HTML；t為外觀。"""
    head = "".join(f'<th align="{"left" if j == 0 else "right"}">{c}</th>' for j, c in enumerate(table.columns))
    body = "".join("<tr>" + "".join(f'<td align="{"left" if isinstance(v, str) else "right"}">{shown(v, c, row[0])}</td>' for c, v in zip(table.columns, row)) + "</tr>"
                   for row in table.itertuples(index=False))
    return (f'<style>body {{ color: {t.ink}; }}</style><h3>分析結果</h3><table cellspacing="0" cellpadding="4" width="100%"><tr>{head}</tr>{body}</table>'
            + "".join(f"<p>{n}</p>" for n in notes))


class AdvancedPanel(QWidget):
    """進階分析分頁。計算由charts.advanced負責，結果存在Session上；本類別只負責啟動、回報進度、中止與呈現。

    每項分析各有一個按鈕。算過的分析再按一次只切換顯示，不重算；更換網絡後全部重來。
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = self.theme = self.thread_ = self.running = None
        self.done = set()
        self.buttons = {k: QPushButton(name) for k, name in EXTRA.items()}
        self.note = QLabel("生成網絡後，才能開始分析。")
        self.note.setObjectName("hint")
        self.bar = QProgressBar(maximumWidth=240, visible=False)
        self.stop_button = QPushButton("中止", visible=False)
        top = QHBoxLayout()
        for b in self.buttons.values():
            top.addWidget(b)
        top.addWidget(self.note, 1)
        top.addWidget(self.bar)
        top.addWidget(self.stop_button)
        self.blank = QLabel(IDLE, alignment=Qt.AlignmentFlag.AlignCenter)
        self.blank.setObjectName("hint")
        self.stack = QStackedWidget()
        self.stack.addWidget(self.blank)
        self.charts, self.texts, self.pages = {}, {}, {}
        for k in EXTRA:
            self.charts[k], self.texts[k] = ChartPanel(k), QTextBrowser()
            self.texts[k].setMinimumWidth(300)
            page = QSplitter()
            page.addWidget(self.charts[k])
            page.addWidget(self.texts[k])
            page.setStretchFactor(0, 1)
            page.setStretchFactor(1, 0)
            page.setSizes([800, 330])
            page.setChildrenCollapsible(False)
            self.pages[k] = page
            self.stack.addWidget(page)
            self.buttons[k].clicked.connect(lambda _=False, k=k: self.start(k))
        self.stop_button.clicked.connect(self.cancel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addLayout(top)
        lay.addWidget(self.stack, 1)
        self._state()

    def set_session(self, session, theme):
        """更換網絡或外觀。更換網絡時放棄進行中的計算與先前的結果；只換外觀時重繪已算過的分析。"""
        if session is not self.session:
            self.cancel()
            self.running = None                           # 進行中的計算屬於舊的網絡，完成時不再採用
            self.done.clear()
            self.stack.setCurrentWidget(self.blank)
        self.session, self.theme = session, theme
        for k in self.done:
            self._present(k)
        self._state()

    def start(self, key):
        """按下按鈕：已算過就切換顯示，否則在背景開始計算。沒有網絡或另一項分析進行中時不理會。"""
        if self.session is None or self.running:
            return
        if key in self.done:
            self.stack.setCurrentWidget(self.pages[key])
            return
        session = self.session
        self.running = key
        self.thread_ = TaskThread(lambda progress: WORK[key][0](session, progress), self)
        self.thread_.progressed.connect(self.bar.setValue)
        self.thread_.succeeded.connect(lambda: self._finished(key, session))
        self.thread_.failed.connect(lambda text: self._failed(key, session, text))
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

    def _finished(self, key, session):
        """計算完成：顯示圖表與摘要。網絡已更換時，這份結果屬於舊的網絡，不採用。"""
        if session is not self.session or self.running != key:
            return
        self.running = None
        self.done.add(key)
        self._present(key)
        self.stack.setCurrentWidget(self.pages[key])
        self._state()

    def _failed(self, key, session, text):
        """計算中止或失敗：恢復按鈕；text為空字串代表使用者中止，否則顯示原因。"""
        if session is not self.session or self.running != key:
            return
        self.running = None
        self._state()
        if text:
            QMessageBox.warning(self, "無法完成", text)

    def _present(self, key):
        """把目前的網絡與外觀交給某一項分析的圖表，並更新右側的摘要。結果已在Session上，不會重算。"""
        self.charts[key].set_session(self.session, self.theme)
        self.texts[key].setHtml(html(*WORK[key][1](self.session), self.theme))

    def _state(self):
        """依目前的狀態設定按鈕、進度條與提示文字。"""
        busy = self.running is not None
        for b in self.buttons.values():
            b.setEnabled(self.session is not None and not busy)
        self.bar.setVisible(busy)
        self.stop_button.setVisible(busy)
        self.note.setText("生成網絡後，才能開始分析。" if self.session is None else f"正在計算{EXTRA[self.running]}…" if busy else IDLE)
