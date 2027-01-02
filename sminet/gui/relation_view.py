"""接觸關係圖與場所關係圖的分頁：左為焦點節點與其鄰居的子圖，右為整個網絡的統計、焦點的說明與度分布。"""
from __future__ import annotations
import math
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QSplitter, QTextBrowser, QVBoxLayout, QWidget
from ..analysis.graph import local_clustering
from ..charts.figures import draw_degree
from ..charts.projection import SIDES, build, layout, neighbourhood, neighbours
from ..core.params import BANDS, CATEGORY, CATEGORY_ZH, OPEN, ROLE_ZH
from ..core.structure import place_name
from .network_view import KINDS, Canvas, Painter
from .summary_panel import num

ABOUT = {"P": "節點是人。兩人同一天連結至少一個共同場所即相連（D-08）；藍色為緊密接觸，即兩人熟識（D-07），橘色為偶然接觸。",
         "E": "節點是場所。兩個場所同一天至少有一位共同的人即相連；藍色為固定往來，即至少有一人以固定分身點連向兩處，橘色為隨機往來。"}
LISTED = 20             # 右側說明最多列出的鄰居數


class RelationView(QWidget, Painter):
    """一個單模投影的分頁；side為"P"時是接觸關係圖，為"E"時是場所關係圖。

    投影、統計與子圖都由charts.projection計算，本類別只負責呈現與導覽。整個網絡無法全部畫出，
    因此畫布只畫焦點與其鄰居（含鄰居彼此之間的邊），統計則是整個網絡的。焦點以節點的編號表示。
    """

    def __init__(self, side, parent=None):
        super().__init__(parent)
        self.side, self.session, self.theme, self.projection, self.dirty = side, None, None, None, False
        self.history, self.focus = [], None
        self.pick = QComboBox(sizeAdjustPolicy=QComboBox.SizeAdjustPolicy.AdjustToContents, minimumContentsLength=11)
        if side == "P":
            self.pick.addItems(["快速選擇個人…", "接觸度最高者", "隨機超級節點", *[f"隨機{r}" for r in ROLE_ZH]])
        else:
            self.pick.addItems(["快速選擇場所…", "相鄰場所最多者", "人數最多的開放場所", *[f"隨機{name}" for name, _ in KINDS]])
        self.search = QLineEdit(placeholderText=f"輸入{side}12", maximumWidth=130, clearButtonEnabled=True)
        self.limit = QSpinBox(minimum=5, maximum=200, value=60, singleStep=5, prefix="最多 ", suffix=" 個鄰居")
        self.back = QPushButton("上一個", enabled=False)
        self.fitb = QPushButton("符合視窗")
        bar = QHBoxLayout()
        for x in (self.pick, self.search, self.limit):
            bar.addWidget(x)
        bar.addStretch(1)
        bar.addWidget(self.back)
        bar.addWidget(self.fitb)
        self.canvas = Canvas()
        self.canvas.setMinimumWidth(420)
        self.legend = QLabel(self.canvas)
        self.legend.setObjectName("legend")
        self.legend.move(10, 10)
        self.info = QTextBrowser(openLinks=False)
        self.figure = Figure(figsize=(3.8, 2.7), dpi=100)
        self.plot = FigureCanvasQTAgg(self.figure)
        self.plot.setMinimumHeight(250)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.info)
        right.addWidget(self.plot)
        right.setStretchFactor(0, 1)
        right.setStretchFactor(1, 0)
        right.setMinimumWidth(340)
        right.setChildrenCollapsible(False)
        split = QSplitter()
        split.addWidget(self.canvas)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([730, 390])
        split.setChildrenCollapsible(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addLayout(bar)
        lay.addWidget(split, 1)
        self.pick.activated.connect(self._picked)
        self.search.returnPressed.connect(self._searched)
        self.limit.valueChanged.connect(lambda _: self.draw())
        self.back.clicked.connect(self._back)
        self.fitb.clicked.connect(self.canvas.fit)
        self.canvas.clicked.connect(self.go)
        self.info.anchorClicked.connect(lambda u: self.go(self.parse(u.toString())))

    # ---------- 資料與焦點 ----------
    def set_session(self, session, theme):
        """更換網絡或外觀；分頁未顯示時只做記號，等到顯示時才計算與重繪。更換網絡時清除瀏覽紀錄。"""
        if session is not self.session:
            self.projection = self.focus = None
            self.history.clear()
            self.back.setEnabled(False)
        self.session, self.theme, self.dirty = session, theme, True
        if self.isVisible():
            self.refresh()

    def showEvent(self, e):
        """切換到本分頁時，補做延後的計算與重繪。"""
        super().showEvent(e)
        self.refresh()

    def refresh(self):
        """只有分頁顯示且資料已更新時才重繪；更換網絡後先計算投影，並選一個具代表性的焦點。"""
        if not (self.dirty and self.session):
            return
        if self.projection is None:
            self.projection = build(self.session, self.side)
            self.focus = self._default()
        self.dirty = False
        draw_degree(self.figure, self.projection, self.theme)
        self.plot.draw_idle()
        self.draw()

    def _default(self):
        """預設的焦點：度居中的節點。人只在當天有隨機造訪者之中挑選，場所只在開放場所之中挑選；沒有這類節點時由全部節點挑選。"""
        s, d = self.session, self.projection.degree
        pool = np.flatnonzero(s.random > 0) if self.side == "P" else np.flatnonzero(s.world.s >= OPEN[0])
        pool = pool if len(pool) else np.arange(len(d))
        return int(pool[np.argsort(d[pool], kind="stable")[len(pool) // 2]])

    def parse(self, text):
        """將"P12"（接觸關係圖）或"E30"（場所關係圖）轉為節點；格式不符、屬於另一側或超出範圍時回傳None。"""
        t = text.strip().upper()
        if self.projection and len(t) > 1 and t[0] == self.side and t[1:].isdigit() and int(t[1:]) < len(self.projection.degree):
            return (self.side, int(t[1:]))
        return None

    def go(self, node):
        """將焦點移到node（("P",i)或("E",e)），並把原焦點加入瀏覽紀錄；屬於另一側的節點不予理會。"""
        if node is None or self.projection is None or node[0] != self.side or node[1] == self.focus:
            return
        self.history.append(self.focus)
        self.back.setEnabled(True)
        self.focus = node[1]
        self.draw()

    def _back(self):
        """回到上一個焦點。"""
        if self.history:
            self.focus = self.history.pop()
            self.back.setEnabled(bool(self.history))
            self.draw()

    def _searched(self):
        """依輸入的編號切換焦點；無效時以紅框提示。"""
        node = self.parse(self.search.text())
        self.search.setStyleSheet("" if node else "border: 1px solid #dc3c3d;")
        self.go(node)

    def _picked(self, i):
        """處理快速選單的選擇；第0項只是提示文字。"""
        if self.projection is None or i == 0:
            return
        s, d = self.session, self.projection.degree
        if self.side == "P":
            pool = [np.argmax(d)] if i == 1 else s.supers if i == 2 else np.flatnonzero(s.world.r == i - 3)
        else:
            op = np.flatnonzero(s.world.s >= OPEN[0])
            pool = [np.argmax(d)] if i == 1 else op[np.argsort(s.count[op], kind="stable")[-1:]] if i == 2 else np.flatnonzero(KINDS[i - 3][1](s.world))
        if len(pool):
            self.go((self.side, int(np.random.default_rng().choice(pool))))
        else:
            self.info.setHtml("<p>這個網絡中沒有符合條件的節點。</p>")

    # ---------- 繪製 ----------
    def draw(self):
        """重繪焦點與其鄰居的子圖、圖例與右側說明。鄰居彼此之間的邊畫得較淡，以免蓋過焦點的邊。"""
        if self.projection is None:
            return
        pr, v, t, w = self.projection, self.focus, self.theme, self.session.world
        self.canvas.scene().clear()
        self.canvas.setBackgroundBrush(QColor(t.surface))
        nodes, edges, hidden = neighbourhood(pr, v, self.limit.value())
        z = (46 if self.side == "P" else 90) * math.sqrt(len(nodes))      # 場所的方塊較大，間距也放大
        at = {x: QPointF(a * z, b * z) for x, (a, b) in layout(nodes, edges).items()}
        for a, b, _, blue in edges:
            self._edge(at[a], at[b], blue, faint=v not in (a, b))
        tie = {a if b == v else b: blue for a, b, _, blue in edges if v in (a, b)}      # 各鄰居與焦點之間的邊是否為藍色
        for x in nodes[1:]:
            if self.side == "P":
                self._person(x, at[x], t.series[0] if tie[x] else t.series[1])
            else:
                self._venue(x, at[x], label=False, color=t.parts[CATEGORY[w.s[x]]])      # 鄰居以顏色表示類別，名稱見游標提示
        if self.side == "P":
            self._person(v, at[v], t.ink, 11, True)
        else:
            self._venue(v, at[v], big=True, color=t.parts[CATEGORY[w.s[v]]])
        self.legend.setText(self._legend_html())
        self.legend.adjustSize()
        self.info.document().setDefaultStyleSheet(f"a {{ color: {t.series[0]}; text-decoration: none; }} body {{ color: {t.ink}; }}")
        self.info.setHtml(self._html(len(nodes) - 1, len(edges), hidden))
        self.canvas.fit()

    def _legend_html(self):
        """圖例。連線的藍色與橘色與其他分頁一致。接觸關係圖中，節點的顏色表示它與焦點的關係；場所關係圖中，方塊的顏色表示場所的類別。"""
        t = self.theme
        dot = lambda c, s: f'<span style="color:{c}; font-size:14px">{s}</span>'
        _, _, blue, orange, *_ = SIDES[self.side]
        if self.side == "P":
            return f"{dot(t.series[0], '●━')} {blue}（熟識）<br>{dot(t.series[1], '●━')} {orange}<br>{dot(t.ink, '●')} 焦點"
        kinds = "　".join(f"{dot(c, '■')} {name}" for c, name in zip(t.parts, CATEGORY_ZH))
        return f"{dot(t.series[0], '━')} {blue}<br>{dot(t.series[1], '━')} {orange}<br>{kinds}"

    def _html(self, shown, lines, hidden):
        """右側說明：投影的定義、整個網絡的統計，以及焦點的度、群聚係數與鄰居。shown、lines與hidden為畫出的鄰居數、邊數與未畫出的鄰居數。"""
        pr, v, s = self.projection, self.focus, self.session
        w = s.world
        title, node, blue, orange, deg, wt = SIDES[self.side]
        rows = "".join(f'<tr><td>{k.replace("　", "&nbsp;&nbsp;&nbsp;")}</td><td align="right">{num(x)}</td></tr>' for k, x in pr.stats.items())
        nb, weight, _ = neighbours(pr, v)
        d, b = int(pr.degree[v]), int(pr.blue_degree[v])
        if self.side == "P":
            head, name = f"P{v}　{ROLE_ZH[w.r[v]]}，{BANDS[w.g[v]]}歲", lambda x: f"P{x}"
        else:
            head = f"E{v}　{place_name(w, v)}（{CATEGORY_ZH[CATEGORY[w.s[v]]]}），{s.count[v]:,}人／容量{w.C[v]:,}人"
            name = lambda x: f"{place_name(w, x)} E{x}"
        links = "、".join(f'<a href="{self.side}{x}">{name(x)}</a>（{k}）' for x, k in zip(nb[:LISTED].tolist(), weight[:LISTED].tolist()))
        return (f"<h3>{title}</h3><p>{ABOUT[self.side]}</p><p>下表是整個網絡的統計；左圖只畫出焦點與其鄰居。</p>"
                f'<table cellspacing="0" cellpadding="3" width="100%"><tr><th align="left">整個網絡</th><th align="right">數值</th></tr>{rows}</table>'
                f"<h3>焦點　{head}</h3><p>{deg} <b>{d:,}</b>（{blue}{b:,}、{orange}{d - b:,}）<br>群聚係數 {local_clustering(pr.weight, [v])[0]:.3f}</p>"
                f"<p>畫出{shown:,}個鄰居與{lines:,}條邊" + (f"；另有{hidden:,}個鄰居未畫出，可提高鄰居數的上限。</p>" if hidden else "。</p>")
                + (f"<p>鄰居（括號內為{wt}）：{links}{'…' if len(nb) > LISTED else ''}</p>" if len(nb) else f"<p>這個{node}沒有鄰居。</p>"))
