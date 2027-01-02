"""互動式網絡視圖：個人網絡、場所成員與抽樣子網。可縮放、拖曳，點選節點即可切換焦點。"""
from __future__ import annotations
import math
import networkx as nx
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QGraphicsEllipseItem, QGraphicsRectItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QSpinBox, QSplitter, QTextBrowser, QVBoxLayout, QWidget)
from ..core.params import BANDS, BUSINESS, BUSINESS_ZH, CATEGORY, CATEGORY_ZH, HOME, NONE, OPEN, RESIDENCE, ROLE_ZH, SITTER, TYPE_ZH
from ..core.structure import place_name

KIND = ("根分身點", "第一固定", "第二固定")


# 場所模式的快速選單：(名稱, 選取函式)。各型別在前，營業家庭在後；居家托育只以保母家的形式出現
KINDS = [(TYPE_ZH[j], lambda w, j=j: (w.s == j) & (w.t == NONE)) for j in range(len(TYPE_ZH)) if j != SITTER]
KINDS += [(BUSINESS_ZH[b], lambda w, b=b: w.t == b) for b in BUSINESS]


class Canvas(QGraphicsView):
    """可縮放、拖曳並點選節點的畫布；點選節點時發出clicked訊號，內容為("P",i)或("E",e)。"""
    clicked = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self._press = None

    def wheelEvent(self, e):
        """滾輪縮放，倍率限制在0.03至12之間。"""
        f = 1.0015 ** e.angleDelta().y()
        z = self.transform().m11() * f
        if 0.03 < z < 12:
            self.scale(f, f)

    def mousePressEvent(self, e):
        """記錄按下的位置，供區分點選與拖曳。"""
        self._press = e.position()
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        """位移小於4像素時視為點選，並回報節點。"""
        super().mouseReleaseEvent(e)
        if self._press is not None and (e.position() - self._press).manhattanLength() < 4:
            it = self.itemAt(e.position().toPoint())
            while it is not None and it.data(0) is None:
                it = it.parentItem()
            if it is not None:
                self.clicked.emit(it.data(0))
        self._press = None

    def fit(self):
        """縮放至看見全部內容。"""
        r = self.scene().itemsBoundingRect().adjusted(-30, -30, 30, 30)
        self.scene().setSceneRect(r.adjusted(-r.width(), -r.height(), r.width(), r.height()))
        self.fitInView(r, Qt.AspectRatioMode.KeepAspectRatio)


class Painter:
    """畫布上共用的繪圖元件：連線、人與場所。使用它的類別須是QWidget，並提供session、theme與canvas。"""

    def _edge(self, a, b, fixed, faint=False):
        """畫一條連線；fixed為真時用藍色（固定分身點、緊密接觸或固定往來），否則用橘色（隨機分身點、偶然接觸或隨機往來）。"""
        c = QColor(self.theme.series[0] if fixed else self.theme.series[1])
        c.setAlphaF(0.28 if faint else 0.75)
        self.canvas.scene().addLine(a.x(), a.y(), b.x(), b.y(), QPen(c, 1.0 if faint else 2.0)).setZValue(0)

    def _person(self, i, pos, color, r=6.0, ring=False):
        """畫一個人；ring表示目前焦點。"""
        w = self.session.world
        it = QGraphicsEllipseItem(QRectF(-r, -r, 2 * r, 2 * r))
        it.setPos(pos)
        it.setBrush(QBrush(QColor(color)))
        it.setPen(QPen(QColor(self.theme.ink if ring else self.theme.surface), 2.5 if ring else 1.5))
        it.setToolTip(f"P{i}　{ROLE_ZH[w.r[i]]}，{BANDS[w.g[i]]}歲\n接觸度{self.session.degree[i]:,}，分身點{self.session.fixed[i] + self.session.random[i]}個")
        it.setData(0, ("P", int(i)))
        it.setCursor(Qt.CursorShape.PointingHandCursor)
        it.setZValue(3 if ring else 2)
        self.canvas.scene().addItem(it)

    def _venue(self, e, pos, label=True, big=False, color=None):
        """畫一個場所；邊長隨人數的對數增加。color省略時用場所的中性色。"""
        w, n = self.session.world, int(self.session.count[e])
        r = 7 + 3.2 * math.log10(max(n, 1)) + (5 if big else 0)
        it = QGraphicsRectItem(QRectF(-r, -r, 2 * r, 2 * r))
        it.setPos(pos)
        it.setBrush(QBrush(QColor(color or self.theme.place)))
        it.setPen(QPen(QColor(self.theme.ink if big else self.theme.surface), 2.5 if big else 1.5))
        it.setToolTip(f"E{e}　{place_name(w, e)}\n{n:,}人／容量{w.C[e]:,}人")
        it.setData(0, ("E", int(e)))
        it.setCursor(Qt.CursorShape.PointingHandCursor)
        it.setZValue(4)
        self.canvas.scene().addItem(it)
        if label:
            t = self.canvas.scene().addSimpleText(f"{place_name(w, e)} {n:,}／{w.C[e]:,}", QFont(self.font().family(), 10))
            t.setBrush(QColor(self.theme.ink))
            b = t.boundingRect()
            t.setPos(pos.x() - b.width() / 2, pos.y() + r + 2)
            t.setZValue(5)
            back = QColor(self.theme.surface)              # 文字底色，避免連線穿過標籤
            back.setAlphaF(0.82)
            self.canvas.scene().addRect(b.translated(t.pos()).adjusted(-2, 0, 2, 0), QPen(Qt.PenStyle.NoPen), QBrush(back)).setZValue(1)


class NetworkView(QWidget, Painter):
    """節點以("P",i)或("E",e)表示，與analysis.graph的NetworkX圖形相同。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.session = self.theme = None
        self.history, self.focus = [], None
        self.mode = QComboBox()
        self.mode.addItems(["個人網絡", "場所成員", "抽樣子網"])
        self.pick = QComboBox(sizeAdjustPolicy=QComboBox.SizeAdjustPolicy.AdjustToContents, minimumContentsLength=11)
        self.search = QLineEdit(placeholderText="輸入P12或E30", maximumWidth=130, clearButtonEnabled=True)
        self.limit = QSpinBox(minimum=5, maximum=400, value=30, singleStep=5, prefix="每場所最多 ", suffix=" 人")
        self.back = QPushButton("上一個", enabled=False)
        self.fitb = QPushButton("符合視窗")
        bar = QHBoxLayout()
        for x in (self.mode, self.pick, self.search, self.limit):
            bar.addWidget(x)
        bar.addStretch(1)
        bar.addWidget(self.back)
        bar.addWidget(self.fitb)
        self.canvas = Canvas()
        self.legend = QLabel(self.canvas)
        self.legend.setObjectName("legend")
        self.legend.move(10, 10)
        self.info = QTextBrowser(openLinks=False)
        self.info.setMinimumWidth(300)
        self.canvas.setMinimumWidth(420)
        split = QSplitter()
        split.addWidget(self.canvas)
        split.addWidget(self.info)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        split.setSizes([800, 310])
        split.setChildrenCollapsible(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addLayout(bar)
        lay.addWidget(split, 1)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.pick.activated.connect(self._picked)
        self.search.returnPressed.connect(self._searched)
        self.limit.valueChanged.connect(lambda _: self.draw())
        self.back.clicked.connect(self._back)
        self.fitb.clicked.connect(self.canvas.fit)
        self.canvas.clicked.connect(self.go)
        self.info.anchorClicked.connect(lambda u: self.go(self.parse(u.toString())))
        self._choices()

    # ---------- 焦點與導覽 ----------
    def set_session(self, session, theme):
        """更換網絡時清除瀏覽紀錄並選擇預設焦點；只更換外觀時保留焦點。"""
        new = session is not self.session
        self.session, self.theme = session, theme
        if new:
            self.history.clear()
            self.back.setEnabled(False)
            self.sample_seed = 0
            self.focus = None
            self._mode_changed()
        else:
            self.draw()

    def parse(self, text):
        """將"P12"、"E30"轉為節點；格式不符或超出範圍時回傳None。"""
        t = text.strip().upper()
        if self.session and len(t) > 1 and t[0] in "PE" and t[1:].isdigit():
            n = self.session.world.N if t[0] == "P" else self.session.world.M
            if int(t[1:]) < n:
                return (t[0], int(t[1:]))
        return None

    def go(self, node):
        """將焦點移到node，並把原焦點加入瀏覽紀錄。"""
        if node is None or self.session is None or node == self.focus:
            return
        if self.focus is not None:
            self.history.append(self.focus)
            self.back.setEnabled(True)
        self._show(node)

    def _show(self, node):
        """顯示node，並使模式選單與節點種類一致。"""
        self.focus = node
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(0 if node[0] == "P" else 1)
        self.mode.blockSignals(False)
        self._choices()
        self.draw()

    def _back(self):
        """回到上一個焦點。"""
        if self.history:
            self._show(self.history.pop())
            self.back.setEnabled(bool(self.history))

    def _searched(self):
        """依輸入的編號切換焦點；無效時以紅框提示。"""
        node = self.parse(self.search.text())
        self.search.setStyleSheet("" if node else "border: 1px solid #dc3c3d;")
        self.go(node)

    def _choices(self):
        """依目前模式更新快速選單。"""
        m = self.mode.currentIndex()
        self.pick.clear()
        if m == 0:
            self.pick.addItems(["快速選擇個人…", "接觸度最高者", "隨機超級節點", *[f"隨機{r}" for r in ROLE_ZH]])
        elif m == 1:
            self.pick.addItems(["快速選擇場所…", "人數最多的開放場所", *[f"隨機{name}" for name, _ in KINDS]])
        else:
            self.pick.addItems(["重新抽樣", "約40人", "約80人", "約150人"])
        self.limit.setVisible(m != 2)

    def _mode_changed(self):
        """切換模式；沒有合適的焦點時選一個具代表性的節點。"""
        self._choices()
        if not self.session:
            return
        s, m = self.session, self.mode.currentIndex()
        if m == 0 and (self.focus is None or self.focus[0] != "P"):
            busy = np.flatnonzero(s.random > 0) if (s.random > 0).any() else np.arange(s.world.N)
            self.focus = ("P", int(busy[np.argsort(s.degree[busy])[len(busy) // 2]]))     # 有隨機造訪者中，接觸度居中的一位
        elif m == 1 and (self.focus is None or self.focus[0] != "E"):
            op = np.flatnonzero(s.world.s >= OPEN[0])
            self.focus = ("E", int(op[np.argsort(s.count[op])[int(len(op) * 0.75)]]))
        self.draw()

    def _picked(self, i):
        """處理快速選單的選擇；第0項只是提示文字（抽樣子網模式則為重新抽樣）。"""
        if not self.session:
            return
        s, m = self.session, self.mode.currentIndex()
        rng = np.random.default_rng()
        if m == 2:
            self.sample_size = {1: 40, 2: 80, 3: 150}.get(i, getattr(self, "sample_size", 80))
            self.sample_seed += 1
            self.draw()
            return
        if i == 0:
            return
        if m == 0:
            pool = [np.argmax(s.degree)] if i == 1 else s.supers if i == 2 else np.flatnonzero(s.world.r == i - 3)
        else:
            op = np.flatnonzero(s.world.s >= OPEN[0])
            pool = [op[np.argmax(s.count[op])]] if i == 1 else np.flatnonzero(KINDS[i - 2][1](s.world))
        if len(pool):
            self.go(("P" if m == 0 else "E", int(rng.choice(pool))))
        else:
            self.info.setHtml("<p>這個網絡中沒有符合條件的節點。</p>")

    # ---------- 繪製 ----------
    def draw(self):
        """依模式重繪畫布、圖例與右側說明。"""
        if not self.session:
            return
        self.canvas.scene().clear()
        self.canvas.setBackgroundBrush(QColor(self.theme.surface))
        self.info.document().setDefaultStyleSheet(f"a {{ color: {self.theme.series[0]}; text-decoration: none; }} body {{ color: {self.theme.ink}; }}")
        m = self.mode.currentIndex()
        (self._ego, self._place, self._sample)[m]()
        self.legend.setText(self._legend_html(m))
        self.legend.adjustSize()
        self.canvas.fit()

    def _legend_html(self, m):
        """目前模式的圖例。藍色為固定或熟識，橘色為隨機或偶然，與各圖表一致。"""
        a, b, g = self.theme.series[0], self.theme.series[1], self.theme.place
        dot = lambda c, s: f'<span style="color:{c}; font-size:14px">{s}</span>'
        t = {0: ("熟識（緊密接觸）", "非熟識（偶然接觸）"), 1: ("固定成員", "訪客（隨機分身點）"), 2: ("固定分身點", "隨機分身點")}[m]
        mark = "━" if m == 2 else "●"
        return f"{dot(a, mark)} {t[0]}<br>{dot(b, mark)} {t[1]}<br>{dot(g, '■')} 場所（人數／容量）"

    def _members(self, e, skip=None):
        """場所成員，固定成員優先；回傳(顯示者, 總人數)。"""
        w = self.session.world
        m = np.flatnonzero(w.me == e)
        m = m[np.argsort(w.ml[m], kind="stable")]
        p = [(int(w.mi[x]), int(w.ml[x])) for x in m if w.mi[x] != skip]
        return p[:self.limit.value()], len(p)

    def _ego(self):
        """個人網絡：中心為焦點，內圈為其場所，外圈為各場所的其他人；扇形角度依顯示人數分配。"""
        s, i = self.session, self.focus[1]
        w = s.world
        idx = np.flatnonzero(w.mi == i)
        idx = idx[np.argsort(w.ml[idx])]
        groups = [(int(w.me[x]), int(w.ml[x]), *self._members(int(w.me[x]), i)) for x in idx]
        known = {int(v) for v in np.r_[s.known[i].indices, s.known[:, i].tocoo().row]}
        weight = np.array([4 + len(g[2]) for g in groups], float)
        span = weight / weight.sum() * 2 * math.pi
        R1 = max(120.0, 34 * len(groups) / math.pi * 1.3)
        at, start, center = {}, -math.pi / 2 - span[0] / 2, QPointF(0, 0)
        for (e, lab, people, total), a in zip(groups, span):
            mid = start + a / 2
            pe = QPointF(R1 * math.cos(mid), R1 * math.sin(mid))
            self._edge(center, pe, lab <= 2)
            fresh = [x for x, _ in people if x not in at]
            per = max(1, int(a * 0.86 * (R1 + 130) / 17))
            for q, x in enumerate(fresh):
                row, k = divmod(q, per)
                c = min(per, len(fresh) - row * per)
                th = start + a * (0.07 + 0.86 * (k + 0.5) / c)
                rr = R1 + 110 + row * 19
                at[x] = QPointF(rr * math.cos(th), rr * math.sin(th))
            for x, l in people:
                self._edge(pe, at[x], l <= 2, faint=True)
            self._venue(e, pe)
            start += a
        for x, pos in at.items():
            self._person(x, pos, self.theme.series[0] if x in known else self.theme.series[1])
        self._person(i, center, self.theme.ink, 11, True)
        hidden = sum(t - len(m) for *_, m, t in groups)
        self.info.setHtml(self._person_html(i, groups, hidden))

    def _place(self):
        """場所成員：中心為場所，成員由內而外排成同心圓，固定成員在前。"""
        e = self.focus[1]
        people, total = self._members(e)
        r, k, row = 80.0, 0, 0
        for x, l in people:
            per = int(2 * math.pi * r / 18)
            if k >= per:
                k, r, row = 0, r + 20, row + 1
                per = int(2 * math.pi * r / 18)
            n = min(per, len(people) - sum(int(2 * math.pi * (80 + 20 * z) / 18) for z in range(row)))
            th = 2 * math.pi * k / max(1, n) - math.pi / 2
            pos = QPointF(r * math.cos(th), r * math.sin(th))
            self._edge(QPointF(0, 0), pos, l <= 2, faint=True)
            self._person(x, pos, self.theme.series[0] if l <= 2 else self.theme.series[1])
            k += 1
        self._venue(e, QPointF(0, 0), big=True)
        self.info.setHtml(self._place_html(e, people, total))

    def _sample(self):
        """抽取數個完整家庭，顯示他們與共同場所的關係（場所至少連結兩名樣本，或為樣本的居住場所）。"""
        s, w = self.session, self.session.world
        rng = np.random.default_rng([self.sample_seed, 5])
        want, chosen = min(getattr(self, "sample_size", 80), w.N), set()
        for h in rng.permutation(np.flatnonzero(w.s == HOME)):
            chosen |= set(w.mi[(w.me == h) & (w.ml == 0)].tolist())      # 只取同住者，不含營業家庭的員工與顧客
            if len(chosen) >= want:
                break
        G = s.graph.subgraph([*(("P", i) for i in chosen), *{("E", int(e)) for e in w.me[np.isin(w.mi, list(chosen))]}])
        keep = [v for v in G if v[0] == "P" or G.degree(v) > 1 or w.s[v[1]] in RESIDENCE]
        H = nx.Graph(G.subgraph(keep))
        nx.set_edge_attributes(H, {(a, b): 3.0 if d["label"] == 0 else 1.0 for a, b, d in H.edges(data=True)}, "pull")
        pos = nx.spring_layout(H, weight="pull", seed=1, iterations=120, k=2.2 / math.sqrt(max(1, len(H))))
        z = 46 * math.sqrt(len(H))
        at = {v: QPointF(float(x) * z, float(y) * z) for v, (x, y) in pos.items()}
        for a, b, d in H.edges(data=True):
            self._edge(at[a], at[b], d["fixed"], faint=d["label"] == 0)
        for v, q in at.items():
            if v[0] == "P":
                self._person(v[1], q, self.theme.ink2, 5.5)
            else:
                self._venue(v[1], q, label=w.s[v[1]] != HOME or w.t[v[1]] != NONE)
        part = nx.number_connected_components(H)
        self.info.setHtml(f"<h3>抽樣子網</h3><p>抽取{len(chosen)}人（完整家庭），以及至少連結2名樣本的場所，共{sum(v[0] == 'E' for v in H)}個。</p>"
                          f"<p>這個子網有{part}個連通分量。家庭之間若有路徑相通，多半是經由職場、班級或開放場所。</p>"
                          "<p>版面由NetworkX的spring_layout計算，座標沒有地理意義。</p><p>點選任一節點可查看其完整網絡。</p>")

    # ---------- 右側說明 ----------
    def _person_html(self, i, groups, hidden):
        """右側的個人說明：角色、外出狀態、接觸度與每個分身點的時間份額（D-04）。"""
        s, w = self.session, self.session.world
        sup = "　<b>超級節點</b>" if i in set(s.supers.tolist()) else ""
        t = {int(e): x for e, x in zip(w.me[w.mi == i], s.share[w.mi == i])}
        rows = "".join(f'<tr><td><a href="E{e}">{place_name(w, e)} E{e}</a></td><td>{KIND[l] if l <= 2 else f"隨機{l - 2}"}</td>'
                       f'<td align="right">{t[e] * 24:.1f}</td><td align="right">{s.count[e]:,}／{w.C[e]:,}</td></tr>' for e, l, *_ in groups)
        lost = int(w.k[i] - s.random[i])
        stay = "" if w.o[i] else "　<b>今天沒有外出</b>"
        return (f"<h3>P{i}　{ROLE_ZH[w.r[i]]}</h3><p>{BANDS[w.g[i]]}歲{sup}{stay}</p>"
                f"<p>接觸度 <b>{s.degree[i]:,}</b>人<br>緊密接觸 {s.close_degree[i]:,}人<br>偶然接觸 {s.casual_degree[i]:,}人</p>"
                f"<p>固定分身點 {s.fixed[i]}個<br>隨機分身點 {s.random[i]}個{f'（另有{lost}個未實現）' if lost else ''}</p>"
                f'<table cellspacing="0" cellpadding="3" width="100%"><tr><th align="left">場所</th><th align="left">分身點</th><th align="right">小時</th><th align="right">人數／容量</th></tr>{rows}</table>'
                + (f"<p>另有{hidden:,}人未畫出，可提高「每場所最多」的人數。</p>" if hidden else ""))

    def _place_html(self, e, people, total):
        """右側的場所說明：人數、容量、固定成員與訪客。"""
        s, w = self.session, self.session.world
        fixed = int(((w.me == e) & (w.ml <= 2)).sum())
        live = int(((w.me == e) & (w.ml == 0)).sum())
        shop = w.t[e] != NONE
        kind = f"{CATEGORY_ZH[CATEGORY[w.s[e]]]}，兼營業；同住者{live:,}人，其中1人為自家經營者" if shop else CATEGORY_ZH[CATEGORY[w.s[e]]]
        names = "、".join(f'<a href="P{x}">P{x}</a>' for x, _ in people[:60])
        return (f"<h3>E{e}　{place_name(w, e)}</h3><p>{kind}</p><p>人數 <b>{total:,}</b>／容量{w.C[e]:,}人{'　<b>額滿</b>' if total == w.C[e] else ''}</p>"
                f"<p>固定成員 {fixed:,}人（名額{w.Q[e]:,}）<br>訪客 {total - fixed:,}人</p>"
                f"<p>固定成員彼此熟識；訪客與其他人僅為偶然接觸，除非他們另有共同的固定場所。</p><p>{names}{'…' if total > 60 else ''}</p>"
                + (f"<p>畫出{len(people):,}人，另有{total - len(people):,}人未畫出。</p>" if total > len(people) else ""))
