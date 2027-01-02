"""介面：以離螢幕方式實際點選操作。"""
import time
import pandas as pd
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from sminet.charts.advanced import ready
from sminet.charts.figures import EXTRA, LAYOUT, POLICY
from sminet.charts.policy import COLUMNS, DEFAULT
from sminet.gui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path):
    w = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    w.show()
    yield w
    w.close()


def wait(app, cond, limit=60):
    t = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.005)
        assert time.time() - t < limit, "逾時"


def generate(app, w, n=600, seed=1):
    w.panel.population.setValue(n)
    w.panel.seed.setValue(seed)
    QTest.mouseClick(w.panel.button, Qt.MouseButton.LeftButton)
    wait(app, lambda: not w.panel.busy)


def test_generate_and_visit_every_tab(app, win):
    generate(app, win)
    assert win.session.world.N == 600 and win.tiles.value["公理成立"].text() == "18／18"
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        app.processEvents()
    for c in win.charts.values():
        assert len(c.panels) == len(LAYOUT[c.page]) and not c.dirty and all(len(p.table) for p in c.panels)


def test_network_navigation(app, win):
    generate(app, win)
    v = win.network
    first = v.focus
    v.search.setText("e700")
    QTest.keyClick(v.search, Qt.Key.Key_Return)
    v.go(("P", 5))
    assert v.focus == ("P", 5) and v.mode.currentIndex() == 0
    v.go(("E", 3))
    assert v.focus == ("E", 3) and v.mode.currentIndex() == 1
    v._back(), v._back()
    assert v.focus[0] in "PE" and first is not None
    assert v.parse("P600") is None and v.parse("X1") is None and v.parse("") is None
    for m in range(3):
        v.mode.setCurrentIndex(m)
        assert v.canvas.scene().items()


def test_every_quick_pick(app, win):
    generate(app, win)
    v = win.network
    for m in range(3):
        v.mode.setCurrentIndex(m)
        for i in range(v.pick.count()):
            v.mode.setCurrentIndex(m)
            v.pick.activated.emit(i)
            app.processEvents()


def test_relation_views(app, win):
    """接觸關係圖與場所關係圖：計算延後到分頁顯示時，並可搜尋、點選、返回、快速選擇與調整鄰居數。"""
    generate(app, win)
    for side, v in win.relations.items():
        other = "E" if side == "P" else "P"
        assert v.projection is None and v.dirty
        win.tabs.setCurrentWidget(v)
        app.processEvents()
        pr, first = v.projection, v.focus
        assert pr.side == side and not v.dirty and v.canvas.scene().items() and "整個網絡" in v.info.toPlainText() and v.figure.axes[0].lines
        assert v.parse(f"{side}0") == (side, 0) and v.parse("X1") is None and v.parse(f"{other}1") is None and v.parse(f"{side}{len(pr.degree)}") is None
        v.search.setText(f"{side.lower()}5")
        QTest.keyClick(v.search, Qt.Key.Key_Return)
        assert v.focus == 5 and v.back.isEnabled()
        v.canvas.clicked.emit((side, 9))
        v.canvas.clicked.emit((other, 3))                 # 屬於另一側的節點不予理會
        assert v.focus == 9
        v._back(), v._back()
        assert v.focus == first and not v.back.isEnabled()
        for i in range(v.pick.count()):
            v.pick.activated.emit(i)
            app.processEvents()
        v.limit.setValue(5)
        v.go((side, int(pr.degree.argmax())))
        assert v.focus == pr.degree.argmax() and "未畫出" in v.info.toPlainText()
        win.set_scheme("dark")                            # 只換外觀：保留投影與焦點
        assert v.projection is pr and v.focus == pr.degree.argmax() and not v.dirty
        win.set_scheme("light")
    generate(app, win, 600, 2)                            # 更換網絡：重新計算，並清除瀏覽紀錄
    assert v.projection is not pr and v.projection.side == "E" and not v.history and not v.back.isEnabled()


def test_summary_tables(app, win, tmp_path):
    """摘要表：分頁顯示時才計算，可匯出CSV；只換外觀時不重算。"""
    generate(app, win)
    t = win.tables
    assert t.dirty and not t.frames
    win.tabs.setCurrentWidget(t)
    app.processEvents()
    role, place = t.frames["role"], t.frames["place"]
    assert not t.dirty and t.tables["role"].rowCount() == len(role) == 14 and t.tables["place"].rowCount() == len(place) > 5
    assert t.tables["role"].item(13, 0).text() == "全體" and t.tables["role"].item(13, 1).text() == "600"
    for key, df in t.frames.items():
        path = tmp_path / f"{key}.csv"
        t.export(key, path)
        back = pd.read_csv(path)
        assert path.read_bytes()[:3] == b"\xef\xbb\xbf" and list(back.columns) == list(df.columns) and len(back) == len(df)
    win.set_scheme("dark")
    assert t.frames["role"] is role and not t.dirty
    generate(app, win, 600, 2)
    assert t.frames["role"] is not role and t.tables["role"].item(13, 1).text() == "600"


def test_advanced_analyses_run_only_on_demand(app, win):
    """進階分析：生成網絡後不自動執行；按下按鈕才計算，完成後顯示四張圖與摘要。算過的再按一次只切換顯示。"""
    a = win.advanced
    assert not any(b.isEnabled() for b in a.buttons.values()) and [b.text() for b in a.buttons.values()] == ["k-核分解", "移除節點分析"]
    generate(app, win)
    s = win.session
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        app.processEvents()
    win.tabs.setCurrentWidget(a)
    assert all(b.isEnabled() for b in a.buttons.values()) and not a.done and not any(ready(s, k) for k in EXTRA) and a.stack.currentWidget() is a.blank
    for key in EXTRA:
        QTest.mouseClick(a.buttons[key], Qt.MouseButton.LeftButton)
        assert a.running == key and not a.buttons[key].isEnabled() and a.bar.isVisible() and a.stop_button.isVisible()
        wait(app, lambda: not a.running)
        app.processEvents()
        assert key in a.done and ready(s, key) and a.stack.currentWidget() is a.pages[key] and not a.bar.isVisible()
        assert len(a.charts[key].panels) == 4 and "分析結果" in a.texts[key].toPlainText() and "%" in a.texts[key].toPlainText()
    QTest.mouseClick(a.buttons["cores"], Qt.MouseButton.LeftButton)
    assert a.running is None and a.stack.currentWidget() is a.pages["cores"]
    win.set_scheme("dark")
    app.processEvents()
    assert a.done == set(EXTRA) and a.charts["cores"].theme.name == "dark" and not a.charts["cores"].dirty
    generate(app, win, 600, 2)
    assert not a.done and a.stack.currentWidget() is a.blank and all(b.isEnabled() for b in a.buttons.values())


def test_advanced_analysis_can_be_cancelled_or_superseded(app, win):
    """中止後恢復按鈕、不留下結果；計算途中更換網絡時，舊網絡的結果不採用。"""
    generate(app, win, 3000)
    a, s = win.advanced, win.session
    QTest.mouseClick(a.buttons["removal"], Qt.MouseButton.LeftButton)
    QTest.mouseClick(a.stop_button, Qt.MouseButton.LeftButton)
    wait(app, lambda: not a.running)
    assert not a.done and not ready(s, "removal") and a.buttons["removal"].isEnabled() and a.stack.currentWidget() is a.blank
    QTest.mouseClick(a.buttons["removal"], Qt.MouseButton.LeftButton)
    generate(app, win, 600, 2)
    a.stop()
    app.processEvents()
    assert win.session is not s and not a.done and a.running is None and a.stack.currentWidget() is a.blank


def test_policy_scenarios_run_only_on_demand(app, win, tmp_path):
    """政策情境：生成網絡後不自動計算；勾選政策、按下「計算」才比較，並可匯出比較表。"""
    p = win.policy
    assert not p.go.isEnabled() and [k for k, b in p.checks.items() if b.isChecked()] == list(DEFAULT) and len(p.checks) == 14
    generate(app, win)
    s = win.session
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        app.processEvents()
    win.tabs.setCurrentWidget(p)
    assert p.go.isEnabled() and p.stack.currentWidget() is p.blank and not ready(s, POLICY) and p.table is None
    QTest.mouseClick(p.none, Qt.MouseButton.LeftButton)
    QTest.mouseClick(p.go, Qt.MouseButton.LeftButton)
    assert not p.running and not p.choice() and "至少" in p.note.text()
    p.checks["school"].setChecked(True)
    p.checks["cap"].setChecked(True)
    p.values["cap"].setValue(20)
    assert p.choice() == {"school": 1.0, "cap": 20}
    QTest.mouseClick(p.go, Qt.MouseButton.LeftButton)
    assert p.running and not p.go.isEnabled() and p.bar.isVisible() and p.stop_button.isVisible()
    wait(app, lambda: not p.running)
    app.processEvents()
    assert ready(s, POLICY) and p.stack.currentWidget() is p.result and len(p.chart.panels) == 4 and p.grid.rowCount() == 4 and p.grid.columnCount() == len(COLUMNS)
    assert [p.grid.item(r, 0).text() for r in range(4)] == ["不採取措施", "1　學校停課（100%）", "2　開放場所人數上限（20人）", "3　以上各項同時實施"]
    assert p.grid.item(0, 5).text() == "0.0%" and p.grid.item(1, 5).text().endswith("%") and p.grid.item(0, 4).text() == f"{s.contacts.nnz:,}"
    p.export(tmp_path / "p.csv")
    back = pd.read_csv(tmp_path / "p.csv")
    assert list(back.columns) == list(COLUMNS) and len(back) == 4 and (tmp_path / "p.csv").read_bytes()[:3] == b"\xef\xbb\xbf"
    p.together.setChecked(False)
    QTest.mouseClick(p.go, Qt.MouseButton.LeftButton)
    wait(app, lambda: not p.running)
    assert p.grid.rowCount() == 3 and "同時實施" not in p.note.text()
    win.set_scheme("dark")
    app.processEvents()
    assert p.table is not None and p.chart.theme.name == "dark" and not p.chart.dirty
    QTest.mouseClick(p.all, Qt.MouseButton.LeftButton)
    assert len(p.choice()) == 14
    generate(app, win, 600, 2)
    assert p.table is None and p.stack.currentWidget() is p.blank and p.go.isEnabled()


def test_policy_scenarios_can_be_cancelled_or_superseded(app, win):
    """中止後恢復按鈕、不留下結果；計算途中更換網絡時，舊網絡的結果不採用。"""
    generate(app, win, 3000)
    p, s = win.policy, win.session
    QTest.mouseClick(p.all, Qt.MouseButton.LeftButton)
    QTest.mouseClick(p.go, Qt.MouseButton.LeftButton)
    QTest.mouseClick(p.stop_button, Qt.MouseButton.LeftButton)
    wait(app, lambda: not p.running)
    assert p.table is None and not ready(s, POLICY) and p.go.isEnabled() and p.stack.currentWidget() is p.blank
    QTest.mouseClick(p.go, Qt.MouseButton.LeftButton)
    generate(app, win, 600, 2)
    p.stop()
    app.processEvents()
    assert win.session is not s and p.table is None and not p.running and p.stack.currentWidget() is p.blank


def test_task_thread_reports_success_and_failure(app):
    from sminet.gui.worker import TaskThread
    for work, want in ((lambda progress: [progress(k / 4) for k in range(5)], "完成"), (lambda progress: 1 / 0, "ZeroDivisionError")):
        seen, out = [], []
        t = TaskThread(work)
        t.progressed.connect(seen.append)
        t.succeeded.connect(lambda: out.append("完成"))
        t.failed.connect(out.append)
        t.start()
        wait(app, lambda: bool(out))
        t.wait()
        assert want in out[0] and (seen == [0, 25, 50, 75, 100] if want == "完成" else not seen)


def test_invalid_parameter_blocks_generation(app, win):
    box = next(b for b, *_ in win.panel.boxes if "c_max" in b.toolTip())
    box.setValue(3000)
    assert not win.panel.button.isEnabled() and "V-02" in win.panel.message.text()
    box.setValue(1000)
    assert win.panel.button.isEnabled()


def test_cancel_keeps_previous_network(app, win):
    generate(app, win)
    before = win.session
    win.panel.population.setValue(60000)
    QTest.mouseClick(win.panel.button, Qt.MouseButton.LeftButton)
    app.processEvents()
    QTest.mouseClick(win.panel.button, Qt.MouseButton.LeftButton)
    wait(app, lambda: not win.panel.busy)
    assert win.session is before


def test_infeasible_population_is_explained(app, win, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: said.append(a[2]))
    win.panel.population.setMinimum(1)
    from sminet.core.generator import Infeasible, generate as g
    from sminet.core.params import Params
    seed = next(s for s in range(500) if _fails(g, Params(), 1, s, Infeasible))
    generate(app, win, 1, seed)
    assert win.session is None and said and "F-" in said[0]


def _fails(g, p, n, s, exc):
    try:
        g(p, n, s)
        return False
    except exc:
        return True


def test_open_saved_run_and_theme(app, win, session, tmp_path):
    from sminet.storage import save_run
    save_run(tmp_path / "r", session.world, session.params, session.seed, session.lost)
    win._launch(str(tmp_path / "r"))
    wait(app, lambda: not win.panel.busy)
    assert win.session.world == session.world
    win.set_scheme("dark")
    assert win.theme.name == "dark"
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        app.processEvents()


def test_hover_reads_values(app, win):
    generate(app, win)
    c = win.charts["degree"]
    win.tabs.setCurrentWidget(c)
    app.processEvents()
    c.canvas.draw()
    p = c.panels[0]
    x, y, text = p.points[0]
    px, py = p.ax.transData.transform((x[1], y[1]))
    ev = type("E", (), dict(inaxes=p.ax, x=px, y=py))
    assert c.nearest(ev) == text[1]
