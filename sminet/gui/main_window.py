"""主視窗：整合參數面板、網絡視圖、接觸關係圖與場所關係圖、各頁圖表、進階分析、政策情境、摘要表與檔案功能。"""
from __future__ import annotations
from pathlib import Path
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox, QSplitter, QTabWidget, QVBoxLayout, QWidget
from .. import __version__
from ..charts import DARK, LIGHT, PAGES
from ..charts.export import export_charts
from ..charts.projection import SIDES
from ..storage import export_graphml, save_run
from .advanced_panel import AdvancedPanel
from .chart_panel import ChartPanel
from .network_view import NetworkView
from .parameter_panel import ParameterPanel
from .policy_panel import PolicyPanel
from .relation_view import RelationView
from .summary_panel import SummaryPanel, Tiles
from .table_panel import TablePanel
from .worker import SessionThread

SCHEMES = {"system": ("跟隨系統", Qt.ColorScheme.Unknown), "light": ("淺色", Qt.ColorScheme.Light), "dark": ("深色", Qt.ColorScheme.Dark)}


def style(t):
    """依外觀t產生Qt樣式表。"""
    return f"""
    QFrame#tile {{ background: {t.surface}; border: 1px solid {t.grid}; border-radius: 6px; }}
    QLabel#tileLabel {{ color: {t.ink2}; font-size: 11px; }}
    QLabel#tileValue {{ color: {t.ink}; font-size: 19px; font-weight: 600; }}
    QLabel#section {{ color: {t.ink}; font-weight: 600; }}
    QLabel#hint {{ color: {t.ink2}; }}
    QLabel#legend {{ background: {t.surface}; color: {t.ink}; border: 1px solid {t.grid}; border-radius: 6px; padding: 6px 9px; }}
    QLabel#validity {{ color: {t.ink2}; padding: 2px 4px; }}
    QLabel#validity[bad="true"] {{ color: {t.critical}; font-weight: 600; }}
    QPushButton#primary {{ background: {t.series[0]}; color: white; border: none; border-radius: 6px; padding: 8px; font-weight: 600; }}
    QPushButton#primary:disabled {{ background: {t.axis}; }}
    """


class MainWindow(QMainWindow):
    """主視窗。流程為：參數面板發出請求→背景執行緒生成並分析→_done接收結果→各分頁更新。"""
    def __init__(self, settings=None):
        super().__init__()
        self.settings = settings or QSettings("canslab1", "SMINet")
        self.session = self.thread_ = None
        self.setWindowTitle(f"SMINet {__version__}　社會分身點二分網絡")
        self.resize(1440, 920)
        self.panel, self.tiles, self.tabs = ParameterPanel(), Tiles(), QTabWidget(documentMode=True)
        self.network, self.summary, self.tables, self.advanced, self.policy = NetworkView(), SummaryPanel(), TablePanel(), AdvancedPanel(), PolicyPanel()
        self.relations = {k: RelationView(k) for k in SIDES}
        self.charts = {k: ChartPanel(k) for k in PAGES}
        self.tabs.addTab(self.network, "網絡視圖")
        for k, v in self.relations.items():
            self.tabs.addTab(v, SIDES[k][0])
        for k, name in PAGES.items():
            self.tabs.addTab(self.charts[k], name)
        self.tabs.addTab(self.advanced, "進階分析")
        self.tabs.addTab(self.policy, "政策情境")
        self.tabs.addTab(self.tables, "摘要表")
        self.tabs.addTab(self.summary, "驗證總表")
        right = QWidget()
        lay = QVBoxLayout(right)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.tiles)
        lay.addWidget(self.tabs, 1)
        split = QSplitter()
        split.addWidget(self.panel)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([310, 1130])
        self.setCentralWidget(split)
        self._menus()
        self.panel.run_requested.connect(self.start)
        self.panel.cancel_requested.connect(lambda: self.thread_ and self.thread_.cancel())
        QApplication.styleHints().colorSchemeChanged.connect(lambda _: self.apply_theme())
        self.set_scheme(self.settings.value("scheme", "system"))
        self.statusBar().showMessage("設定參數後按「生成網絡」。")

    # ---------- 選單與外觀 ----------
    def _menus(self):
        """建立選單。"""
        def add(menu, text, slot, key=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if key:
                a.setShortcut(QKeySequence(key))
            menu.addAction(a)
            return a
        f = self.menuBar().addMenu("檔案")
        add(f, "開啟資料夾…", self.open_run, "Ctrl+O")
        f.addSeparator()
        self.needs = [add(f, "儲存資料表…", self.save_data, "Ctrl+S"), add(f, "匯出GraphML…", self.save_graphml), add(f, "匯出全部圖表…", self.save_charts)]
        for a in self.needs:
            a.setEnabled(False)
        f.addSeparator()
        add(f, "結束", self.close, "Ctrl+Q")
        v = self.menuBar().addMenu("檢視")
        group = QActionGroup(self)
        self.scheme_actions = {}
        for k, (name, _) in SCHEMES.items():
            a = QAction(name, self, checkable=True)
            a.triggered.connect(lambda _=False, k=k: self.set_scheme(k))
            group.addAction(a)
            v.addAction(a)
            self.scheme_actions[k] = a
        h = self.menuBar().addMenu("說明")
        add(h, "關於SMINet", self.about)

    def set_scheme(self, key):
        """切換跟隨系統、淺色或深色，並記住選擇。"""
        key = key if key in SCHEMES else "system"
        self.scheme_actions[key].setChecked(True)
        self.settings.setValue("scheme", key)
        QApplication.styleHints().setColorScheme(SCHEMES[key][1])
        self.apply_theme()

    def apply_theme(self):
        """套用目前外觀；已有網絡時一併重繪。"""
        key = self.settings.value("scheme", "system")     # 部分平台不支援切換外觀，因此明確選擇時以設定為準
        dark = key == "dark" or (key == "system" and QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark)
        self.theme = DARK if dark else LIGHT
        self.setStyleSheet(style(self.theme))
        if self.session:
            self._show()

    # ---------- 執行 ----------
    def start(self, params, population, seed):
        """以參數、人口與種子開始一次生成。"""
        self._launch((params, population, seed))

    def _launch(self, job):
        """啟動背景執行緒；job的內容見SessionThread。執行中再次呼叫則忽略。"""
        if self.thread_ and self.thread_.isRunning():
            return
        self.panel.set_busy(True)
        self.thread_ = SessionThread(job, self)
        self.thread_.progressed.connect(self.panel.show_progress)
        self.thread_.succeeded.connect(self._done)
        self.thread_.failed.connect(self._failed)
        self.thread_.start()

    def _done(self, session):
        """成功完成：更新各分頁，並在狀態列報告規模、未實現造訪與違反的公理。"""
        self.session = session
        self.panel.set_busy(False)
        self._show()
        for a in self.needs:
            a.setEnabled(True)
        w, bad = session.world, [k for k, v in session.axioms.items() if v is False]
        msg = f"已完成：{w.N:,}人、{w.M:,}個場所、{len(w.mi):,}個分身點。"
        if session.lost:
            msg += f"　有{session.lost:,}次造訪找不到可去的場所（占{session.lost / max(1, int(w.k.sum())):.1%}），建議提高人口數或每人場所數。"
        if bad:
            msg += f"　注意：違反公理{'、'.join(bad)}。"
        self.statusBar().showMessage(msg)

    def _show(self):
        """將目前的網絡交給各分頁。"""
        self.tiles.set_session(self.session)
        self.summary.set_session(self.session, self.theme)
        self.network.set_session(self.session, self.theme)
        for c in (*self.relations.values(), *self.charts.values(), self.advanced, self.policy, self.tables):
            c.set_session(self.session, self.theme)

    def _failed(self, text):
        """失敗或中止：恢復操作，保留先前的網絡；text為空字串代表使用者中止。"""
        self.panel.set_busy(False)
        if text:
            self.statusBar().showMessage("未完成。")
            QMessageBox.warning(self, "無法完成", text)
        else:
            self.statusBar().showMessage("已中止，先前的網絡保持不變。" if self.session else "已中止。")

    # ---------- 檔案 ----------
    def open_run(self):
        """選擇資料夾並讀回先前儲存的網絡。"""
        d = QFileDialog.getExistingDirectory(self, "選擇含有persons、places、mirrors與run.json的資料夾")
        if d:
            self._launch(d)

    def _guard(self, action, text):
        """執行寫檔動作，成功時顯示text，失敗時顯示原因。"""
        try:
            action()
            self.statusBar().showMessage(text)
        except OSError as e:
            QMessageBox.warning(self, "無法寫入", str(e))

    def save_data(self):
        """儲存三張資料表與執行設定；資料夾已存在時先詢問。"""
        d = QFileDialog.getExistingDirectory(self, "選擇儲存資料夾")
        if not d:
            return
        s = self.session
        target = Path(d) / f"sminet_N{s.world.N}_seed{s.seed}"
        if target.exists() and QMessageBox.question(self, "資料夾已存在", f"{target.name}已存在，要覆寫其中的資料表嗎？") != QMessageBox.StandardButton.Yes:
            return
        self._guard(lambda: save_run(target, s.world, s.params, s.seed, s.lost, csv=True), f"資料表已存至{target}")

    def save_graphml(self):
        """匯出GraphML。"""
        path, _ = QFileDialog.getSaveFileName(self, "匯出GraphML", f"sminet_N{self.session.world.N}.graphml", "GraphML (*.graphml)")
        if path:
            self._guard(lambda: export_graphml(path, self.session.graph), f"已匯出{path}")

    def save_charts(self):
        """匯出全部的圖表頁；進階分析與政策情境只匯出已經算過的。"""
        d = QFileDialog.getExistingDirectory(self, "選擇圖表輸出資料夾")
        if d:
            try:
                self.statusBar().showMessage(f"{len(export_charts(self.session, d, self.theme))}頁圖表已存至{d}")
            except OSError as e:
                QMessageBox.warning(self, "無法寫入", str(e))

    def about(self):
        """顯示程式資訊。"""
        QMessageBox.about(self, "關於SMINet", f"<h3>SMINet {__version__}</h3><p>社會分身點二分網絡：日常生活接觸網絡的生成、視覺化與驗證。</p>"
                          "<p>模型定義、公理與定理見README.md。</p><p>黃崇源，長庚大學資訊工程學系</p>")

    def closeEvent(self, e):
        """關閉視窗前先中止並等待背景執行緒結束。"""
        if self.thread_ and self.thread_.isRunning():
            self.thread_.cancel()
            self.thread_.wait()
        self.advanced.stop()
        self.policy.stop()
        super().closeEvent(e)

