"""混合型態：誰與誰接觸、接觸發生在哪一類場所，以及人在哪些類別的場所之間往來。只供圖表顯示，不改變網絡，也不屬於規範的條文。

年齡別接觸矩陣    元素(a,b)為年齡組a的人平均每人當天接觸的年齡組b的人數，列為本人、欄為接觸者；分為全部、緊密與偶然接觸（D-08）三個矩陣。
接觸的場合        每一對接觸依其共同場所的類別（家庭類、學校類、職場類與開放場所）分解；兩人可以有數個共同場所，因此各類可以重疊。
場所類別的連結    元素(a,b)為a類場所平均每個相鄰的b類場所數；相鄰即兩處有場所關係，定義與場所關係圖相同（見projection）。
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
from ..core.params import BANDS, CATEGORY, CATEGORY_ZH, NONE, TYPE_ZH
from ..core.relations import split_contacts
from .projection import place_links

KINDS = ("全部接觸", "緊密接觸", "偶然接觸")


def once(s, key, make):
    """同一個Session只計算一次：結果存在Session上，供同一頁的各張圖與摘要表共用。"""
    store = s.__dict__.setdefault("_derived", {})
    if key not in store:
        store[key] = make()
    return store[key]


def split(s):
    """(緊密接觸, 偶然接觸)兩個上三角矩陣（D-08）；Session只保存兩者的度，矩陣在此補算一次。"""
    return once(s, "split", lambda: split_contacts(s.contacts, s.known))


def age_mixing(s):
    """年齡別接觸矩陣：回傳({名稱: K×K陣列}, 各年齡組的人數)，名稱依序為KINDS。

    每一對接觸依兩個方向各計一次，再除以本人所屬年齡組的人數；因此各列的和等於該年齡組的平均接觸度，
    而且(a,b)元素乘以a組的人數，等於(b,a)元素乘以b組的人數。沒有人的年齡組，整列為0。
    """
    def make():
        g, K = s.world.g.astype(np.int64), len(BANDS)
        n = np.bincount(g, minlength=K)

        def matrix(A):
            A = A.tocoo()
            c = np.bincount(g[A.row] * K + g[A.col], minlength=K * K).reshape(K, K)
            return (c + c.T) / np.maximum(n, 1)[:, None]
        return dict(zip(KINDS, map(matrix, (s.contacts, *split(s))))), n
    return once(s, "age", make)


def _pairs(w, m):
    """只用遮罩m選出的分身點做人一側的投影：元素(i,j)為兩人在這些分身點上共有的場所數，只保留i<j。作法與core.relations相同。"""
    X = sp.csr_matrix((np.ones(int(m.sum()), np.int32), (w.mi[m], w.me[m])), shape=(w.N, w.M))
    A = sp.triu((X @ X.T).tocsr(), k=1).tocsr()
    A.eliminate_zeros()
    return A


def setting_contacts(w):
    """依接觸的場合分解接觸權重：回傳四個上三角矩陣，依序為家庭類、學校類、職場類與開放場所，四者之和等於接觸權重（D-08）。

    場合就是共同場所的類別。營業家庭（D-16）兼有兩種場合：兩人都是同住者（都以根分身點連結）時屬於家庭類；
    其餘的人對，即員工、受托幼兒與顧客彼此之間，以及他們與同住者之間，依營業別的類別計入。
    """
    cat = np.array(CATEGORY)
    shop = w.t != NONE
    place = np.where(shop, -1, cat[w.s])[w.me]                        # 各分身點所在場所的類別；營業家庭為-1
    trade = np.where(shop, cat[np.maximum(w.t, 0)], -1)[w.me]         # 各分身點所在營業家庭的營業別類別；其他場所為-1
    out = []
    for c in range(len(CATEGORY_ZH)):
        A = _pairs(w, place == c)
        if (trade == c).any():
            A = A + _pairs(w, trade == c) - _pairs(w, (trade == c) & (w.ml == 0))      # 扣除同住者彼此之間
        out.append(A.tocsr())
    out[0] = (out[0] + _pairs(w, (trade >= 0) & (w.ml == 0))).tocsr()                  # 營業家庭的同住者彼此之間
    for A in out:
        A.eliminate_zeros()
    return out


def settings(s):
    """接觸的場合：每類一列的表。比例都以全部的接觸對為分母；一對接觸可以同時屬於數類，因此各類的比例相加可以超過1。"""
    def make():
        W, K = s.contacts, s.known > 0
        rows = []
        for name, A in zip(CATEGORY_ZH, setting_contacts(s.world)):
            rest = W - A
            rest.eliminate_zeros()
            close = A.multiply(K).nnz
            rows.append((name, A.nnz, A.nnz / max(1, W.nnz), close, A.nnz - close, A.nnz - rest.multiply(A > 0).nnz, int(A.sum())))
        return pd.DataFrame(rows, columns=["場合", "接觸對數", "占全部接觸對的比例", "緊密接觸", "偶然接觸", "只來自這一類的對數", "共同場所的次數"])
    return once(s, "settings", make)


def place_mixing(s):
    """場所類別之間的連結：回傳(4×4陣列, 各類的場所數, 依場所型別的明細表)。

    陣列的元素(a,b)為a類場所平均每個相鄰的b類場所數；各列的和等於該類場所在場所關係圖中的平均度。明細表只列有連結的型別組合。
    """
    def make():
        w = s.world
        Y, cat, T = place_links(w)[0].tocoo(), np.array(CATEGORY)[w.s].astype(np.int64), len(TYPE_ZH)
        kind = w.s.astype(np.int64)

        def count(x, k):
            c = np.bincount(x[Y.row] * k + x[Y.col], minlength=k * k).reshape(k, k)
            return c + c.T, np.bincount(x, minlength=k)
        c, n = count(cat, len(CATEGORY_ZH))
        d, m = count(kind, T)
        rows = [(TYPE_ZH[a], TYPE_ZH[b], int(d[a, b]) // (2 if a == b else 1), d[a, b] / m[a]) for a in range(T) for b in range(T) if d[a, b]]
        return c / np.maximum(n, 1)[:, None], n, pd.DataFrame(rows, columns=["場所型別", "相鄰場所的型別", "連結數", "平均每個場所的相鄰數"])
    return once(s, "places", make)
