"""政策情境：在已生成的網絡上套用公共衛生政策，比較接觸結構的前後差異。只讀取網絡，不改變它，也不屬於規範的條文。

每一項政策都表示為「保留哪些分身點」：政策不新增任何分身點，也不取消根分身點，因此每個人始終留在自己的住處。
緊急狀態（D-15）是其中的極端情形，只保留根分身點。被取消的造訪就此消失，不會改去其他場所；
因此這裡算出的是接觸減少的上限，而且只看結構，不涉及傳播機率。

場所層級    關閉場所是取消它的非根分身點，同住者仍留在家裡；營業家庭依營業別歸類（D-16的對外型別），關閉的是營業的部分。
            人數上限與降載只取消超出的訪客（隨機分身點），固定成員不受影響。
個人層級    居家辦公與分流取消職場或班級的固定分身點；減少外出取消隨機分身點；隔離、檢疫與不外出者只留根分身點。
有隨機成分的政策重複數次取平均，亂數流固定，因此結果可以重現。
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from ..core import relations
from ..core.params import CATEGORY, CLASS, DEPT, ELDER, REST, TYPES
from ..core.structure import World, public_capacity, public_count, public_type

PICK = 121                                                 # 政策情境的亂數流編號；生成網絡用第1至17號流，抽樣與進階分析用第101至112號流，彼此獨立
LEISURE = tuple(TYPES.index(k) for k in ("bar", "club", "museum", "gym", "rink", "cinema"))      # 休閒娛樂與觀展觀賽場所：餐酒館、社團、博物館、運動場館、溜冰館、電影院
BASE, ALL = "不採取措施", "以上各項同時實施"
YOUNG = 3                                                  # 年齡組小於3者未滿15歲
COLUMNS = ("情境", "受影響的人數", "取消的人次", "取消的人次占非根分身點的比例", "接觸對數", "接觸對數的減幅", "平均接觸度", "接觸度的中位數", "緊密接觸度的平均",
           "度的異質性 ⟨d²⟩/⟨d⟩", "最大連通分量占人口的比例", "未滿15歲的平均接觸度", "15至64歲的平均接觸度", "65歲以上的平均接觸度", "每取消一人次減少的接觸對數")


@dataclass(frozen=True)
class Policy:
    """一項政策：名稱、參數與作法。參數以百分比表示者，value為0至1；以人數表示者（percent為假），value就是人數。"""
    key: str
    name: str
    group: str                 # "場所"或"個人"
    label: str                 # 參數的意義，顯示於介面
    default: float
    percent: bool
    keep: object               # (Context, value, rng) → 各分身點是否保留
    note: str = ""             # 作法的說明

    def title(self, value):
        """含參數值的名稱，作為比較表中的情境名稱。"""
        return f"{self.name}（{value:.0%}）" if self.percent else f"{self.name}（{value:,.0f}人）"


@dataclass
class Context:
    """政策所需的網絡資料，每個網絡只整理一次。"""
    w: World
    kind: np.ndarray           # 各場所的對外型別
    cat: np.ndarray            # 各場所的類別：0至3為家庭類、學校類、職場類與開放場所
    root: np.ndarray           # 各分身點是否為根分身點
    fixed: np.ndarray          # 各分身點是否為根以外的固定分身點
    rand: np.ndarray           # 各分身點是否為隨機分身點
    home: np.ndarray           # 各人的住處
    count: np.ndarray          # 各場所的對外人數
    room: np.ndarray           # 各場所的對外容量


def context(s):
    """整理網絡資料（見Context）。"""
    w = s.world
    kind, root = public_type(w), w.ml == 0
    home = np.full(w.N, -1)
    home[w.mi[root]] = w.me[root]
    return Context(w, kind, np.array(CATEGORY)[kind], root, (w.ml >= 1) & (w.ml <= 2), w.ml >= 3, home, public_count(w), public_capacity(w))


def chosen(pool, share, rng):
    """由pool（編號的陣列）隨機選出占share的個數（四捨五入），回傳選中者的編號。"""
    return rng.choice(pool, int(round(share * len(pool))), replace=False) if len(pool) else pool


def _close(c, places, share, rng):
    """關閉places（各場所的布林值）之中占share的場所：取消它們的非根分身點。"""
    shut = np.zeros(c.w.M, bool)
    shut[chosen(np.flatnonzero(places), share, rng)] = True
    return ~(shut[c.w.me] & ~c.root)


def _stay(c, people, share, rng):
    """people（各人的布林值）之中占share的人只留根分身點。"""
    home = np.zeros(c.w.N, bool)
    home[chosen(np.flatnonzero(people), share, rng)] = True
    return ~(home[c.w.mi] & ~c.root)


def _limit(c, limit, rng):
    """各開放場所的對外人數不超過limit（各場所的上限）：固定成員保留，超出的訪客隨機取消；訪客全部取消後仍超過者維持原狀。"""
    w = c.w
    guest = np.flatnonzero(c.rand & (c.cat == 3)[w.me])
    at = w.me[guest]
    order = np.lexsort((rng.random(len(guest)), at))       # 同一場所的訪客排在一起，場所內的次序隨機
    at = at[order]
    first = np.flatnonzero(np.r_[True, at[1:] != at[:-1]]) if len(at) else np.zeros(0, int)
    rank = np.arange(len(at)) - np.repeat(first, np.diff(np.r_[first, len(at)]))      # 各訪客在所屬場所中的名次
    staff = c.count - np.bincount(w.me[guest], minlength=w.M)                         # 各場所訪客以外的對外人數
    keep = np.ones(len(w.mi), bool)
    keep[guest[order[rank >= np.maximum(0, limit - staff)[at]]]] = False
    return keep


def _telework(c, share, rng):
    """在公司部門有固定分身點的人之中，占share的人居家辦公：取消他們在公司部門的固定分身點。"""
    job = c.fixed & (c.kind == DEPT)[c.w.me]
    away = np.zeros(c.w.N, bool)
    away[chosen(np.unique(c.w.mi[job]), share, rng)] = True
    return ~(job & away[c.w.mi])


def _quarantine(c, share, rng):
    """占人口share的個案，連同他們的同住者，只留根分身點。"""
    case = chosen(np.arange(c.w.N), share, rng)
    return ~(np.isin(c.home, c.home[case])[c.w.mi] & ~c.root)


POLICIES = (
    Policy("school", "學校停課", "場所", "停課的班級與補習班", 1.0, True, lambda c, x, g: _close(c, c.cat == 1, x, g), "關閉學校類的場所：班級教室與安親補習班。"),
    Policy("work", "職場關閉", "場所", "關閉的職場", 1.0, True, lambda c, x, g: _close(c, c.cat == 2, x, g), "關閉職場類的場所：公司部門、托嬰中心、居家托育與日照中心。"),
    Policy("leisure", "休閒娛樂場所關閉", "場所", "關閉的場所", 1.0, True, lambda c, x, g: _close(c, np.isin(c.kind, LEISURE), x, g), "關閉餐酒館、社團、博物館、運動場館、溜冰館與電影院。"),
    Policy("dine", "餐飲禁止內用", "場所", "配合的餐廳", 1.0, True, lambda c, x, g: ~(~_close(c, c.kind == REST, x, g) & c.rand), "取消餐廳小吃的訪客，員工照常；包含家庭餐廳。"),
    Policy("cap", "開放場所人數上限", "場所", "每個場所的上限", 100, False, lambda c, x, g: _limit(c, np.full(c.w.M, x), g), "開放場所的人數超過上限時，隨機取消超出的訪客。"),
    Policy("load", "開放場所降載", "場所", "容量的比例", 0.5, True, lambda c, x, g: _limit(c, np.ceil(x * c.room), g), "開放場所的人數不得超過容量的一定比例，超出的訪客隨機取消。"),
    Policy("open", "開放場所全部關閉", "場所", "關閉的場所", 1.0, True, lambda c, x, g: _close(c, c.cat == 3, x, g), "關閉全部的開放場所，包含營業家庭的營業部分。"),
    Policy("telework", "居家辦公", "個人", "居家辦公的人", 0.5, True, _telework, "在公司部門工作的人之中，一部分人不到辦公室；其餘的造訪不變。"),
    Policy("shift", "分流上班上課", "個人", "不到場的人", 0.5, True, lambda c, x, g: ~(c.fixed & np.isin(c.kind, (CLASS, DEPT))[c.w.me] & (g.random(len(c.w.mi)) < x)), "班級教室與公司部門的成員各有一部分當天不到場。"),
    Policy("less", "減少隨機造訪", "個人", "取消的造訪", 0.5, True, lambda c, x, g: ~(c.rand & (g.random(len(c.w.mi)) < x)), "每一次隨機造訪都以相同的機率取消。"),
    Policy("elder", "65歲以上不外出", "個人", "配合的長者", 1.0, True, lambda c, x, g: _stay(c, c.w.g == ELDER, x, g), "65歲以上的人只留在住處。"),
    Policy("isolate", "居家隔離", "個人", "被隔離者占人口", 0.01, True, lambda c, x, g: _stay(c, np.ones(c.w.N, bool), x, g), "隨機選出的個案只留在住處。"),
    Policy("quarantine", "家戶檢疫", "個人", "個案占人口", 0.01, True, _quarantine, "隨機選出的個案與他們的同住者都只留在住處。"),
    Policy("lockdown", "緊急狀態", "個人", "配合的人", 1.0, True, lambda c, x, g: _stay(c, np.ones(c.w.N, bool), x, g), "全面禁止外出，每個人只留根分身點（D-15）。"),
)
BY_KEY = {p.key: p for p in POLICIES}
DEFAULT = {p.key: p.default for p in POLICIES if p.key in ("school", "leisure", "cap", "telework", "less", "elder", "quarantine")}      # 介面預設勾選、也是未指定時所比較的政策


def repeats(w):
    """有隨機成分的政策重複幾次：30,000人以下5次，超過時3次，以免計算過久。"""
    return 5 if w.N <= 30000 else 3


def measure(s, keep):
    """只保留keep選出的分身點時的接觸結構：回傳{指標: 數值}，另含各人的接觸度（鍵為「接觸度」）。"""
    w = s.world
    v = World(w.g, w.r, w.o, w.k, w.s, w.t, w.C, w.Q, w.mi[keep], w.me[keep], w.ml[keep])
    W = relations.contacts(v)
    d = relations.contact_degree(W)
    close = relations.contact_degree(relations.split_contacts(W, relations.acquaintance(v))[0])
    B = sp.csr_matrix((np.ones(len(v.mi), np.int8), (v.mi, w.N + v.me)), shape=(w.N + w.M, w.N + w.M))
    part = connected_components(B, directed=False)[1][:w.N]
    cut = int((~keep).sum())
    mean = lambda x: float(x.mean()) if len(x) else math.nan
    return {"受影響的人數": len(np.unique(w.mi[~keep])), "取消的人次": cut, "取消的人次占非根分身點的比例": cut / max(1, int((w.ml != 0).sum())), "接觸對數": int(W.nnz),
            "平均接觸度": mean(d), "接觸度的中位數": float(np.median(d)), "緊密接觸度的平均": mean(close),
            "度的異質性 ⟨d²⟩/⟨d⟩": float((d.astype(float) ** 2).mean() / d.mean()) if d.mean() > 0 else math.nan,
            "最大連通分量占人口的比例": float(np.bincount(part).max() / w.N), "未滿15歲的平均接觸度": mean(d[w.g < YOUNG]),
            "15至64歲的平均接觸度": mean(d[(w.g >= YOUNG) & (w.g < ELDER)]), "65歲以上的平均接觸度": mean(d[w.g == ELDER]), "接觸度": d}


def masks(s, choice, turn):
    """第turn次重複時，choice（{代號: 參數值}）中各項政策所保留的分身點：{代號: 布林陣列}，依POLICIES的次序。"""
    c = context(s)
    return {p.key: p.keep(c, choice[p.key], np.random.default_rng([turn, PICK, j])) for j, p in enumerate(POLICIES) if p.key in choice}


def evaluate(s, choice=None, combine=True, progress=lambda x: None):
    """比較不採取措施、choice中各項政策單獨實施，以及（combine為真且政策不只一項時）同時實施的接觸結構。

    choice為{政策代號: 參數值}，省略時用DEFAULT。回傳(比較表, {情境: 各人的接觸度})；表的欄位見COLUMNS，
    有隨機成分的政策各欄是數次重複的平均，接觸度則取第一次。結果存在Session上，供圖表使用；progress可拋出例外以中止，此時不留下結果。
    """
    choice = dict(DEFAULT if choice is None else choice)
    assert set(choice) <= set(BY_KEY), set(choice) - set(BY_KEY)
    w, n = s.world, repeats(s.world)
    base = measure(s, np.ones(len(w.mi), bool))
    first = masks(s, choice, 0)
    names = {k: BY_KEY[k].title(choice[k]) for k in first}
    both = combine and len(first) > 1
    total, done = 1 + (len(first) + both) * n, [1]

    def tick():
        """完成一次量測後回報進度。"""
        done[0] += 1
        progress(min(1.0, done[0] / total))
    progress(1 / total)
    rows, degree = [(BASE, base)], {BASE: base["接觸度"]}
    runs = {name: [] for name in (*names.values(), *([ALL] if both else []))}
    for turn in range(n):
        now = first if turn == 0 else masks(s, choice, turn)
        for k, keep in now.items():
            if turn == 0 or not np.array_equal(keep, first[k]):      # 沒有隨機成分的政策每次相同，只算一次
                runs[names[k]].append(measure(s, keep))
            tick()
        if both:
            if turn == 0 or any(not np.array_equal(now[k], first[k]) for k in now):
                runs[ALL].append(measure(s, np.logical_and.reduce(list(now.values()))))
            tick()
    for name, got in runs.items():
        degree[name] = got[0]["接觸度"]
        rows.append((name, {k: float(np.mean([g[k] for g in got])) for k in got[0] if k != "接觸度"}))
    table = pd.DataFrame([{"情境": name, **{k: v for k, v in m.items() if k != "接觸度"}} for name, m in rows])
    table["接觸對數的減幅"] = 1 - table["接觸對數"] / base["接觸對數"] if base["接觸對數"] else math.nan
    table["每取消一人次減少的接觸對數"] = (base["接觸對數"] - table["接觸對數"]) / table["取消的人次"].where(table["取消的人次"] > 0)
    result = (table[list(COLUMNS)], degree)
    s.__dict__.setdefault("_derived", {})["policy"] = result
    return result


def numbered(table):
    """各情境加上編號的名稱：第一列（不採取措施）不編號，其餘依序為1、2、…；圖表與比較表共用同一組編號。"""
    return [n if k == 0 else f"{k}　{n}" for k, n in enumerate(table["情境"])]


def policies(s):
    """最近一次evaluate的結果；尚未計算時，以DEFAULT計算。"""
    got = s.__dict__.get("_derived", {}).get("policy")
    return got if got is not None else evaluate(s)
