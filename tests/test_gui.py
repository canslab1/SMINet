"""介面：以離螢幕方式實際點選操作。"""
import time
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from sminet.charts.figures import LAYOUT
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
    win.tabs.setCurrentIndex(1)
    app.processEvents()
    c = win.charts["degree"]
    c.canvas.draw()
    p = c.panels[0]
    x, y, text = p.points[0]
    px, py = p.ax.transData.transform((x[1], y[1]))
    ev = type("E", (), dict(inaxes=p.ax, x=px, y=py))
    assert c.nearest(ev) == text[1]
