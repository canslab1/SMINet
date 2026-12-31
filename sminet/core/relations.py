r"""由網絡導出的熟識與接觸關係，以及只留根分身點的緊急狀態（D-07～D-09、D-15）。

本檔對應README第4節後半。所有關係都是無向的，以上三角稀疏矩陣表示：元素(i,j)只在i<j時儲存。
接觸關係是當天的「潛在暴露」：兩人同一天到過同一場所，但不一定同時在場（README第2.2節第（一）點）。
接觸率與先後方向不在本版範圍內。
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from .registry import spec
from .structure import World, dec


def _project(w, m):
    """二分網絡在「人」一側的投影：元素(i,j)為兩人在選定分身點上共有的場所數，只保留i<j。

    m為分身點的布林遮罩。關聯矩陣X的元素(i,e)為1，表示第i人連結場所e，因此(XXᵀ)_ij即共有場所數。
    """
    X = sp.csr_matrix((np.ones(int(m.sum()), np.int32), (w.mi[m], w.me[m])), shape=(w.N, w.M))
    A = sp.triu((X @ X.T).tocsr(), k=1).tocsr()           # k=1去除對角線，即排除i=j
    A.eliminate_zeros()
    return A


@spec("D-07")
def acquaintance(w):
    r"""熟識關係𝓚。

    ┌─ 規範 D-07
    │ **熟識關係。** $`\mathcal{K}=\{\{i,j\}:i\ne j,\;F_i\cap F_j\ne\varnothing\}`$。兩人當天透過固
    ┊ 定分身點同在某個場所即為熟識，這個關係隨人移動，與兩人在哪個場所相遇無關。
    └─

    回傳上三角矩陣，元素為1者即為熟識的人對。
    """
    A = _project(w, w.ml <= 2)                            # 只用固定分身點投影：〈$F_i\cap F_j\ne\varnothing$〉
    A.data[:] = 1                                         # 只記錄有無，不記錄共有幾個固定場所
    return A


@spec("D-08")
def contacts(w):
    r"""接觸權重W與接觸圖𝓒。

    ┌─ 規範 D-08
    │ **接觸關係。** 接觸權重為$`W_{ij}=|E_i\cap E_j|`$，即兩人同一天連結的共同場所數；接觸圖為
    ┊ $`\mathcal{C}=\{\{i,j\}:i\neq j,\;W_{ij}>0\}`$。$`\mathcal{C}\cap\mathcal{K}`$稱為緊密接觸，
    ┊ $`\mathcal{C}\setminus\mathcal{K}`$稱為偶然接觸。接觸關係表示當天的潛在暴露，不表示兩人曾經同
    ┊ 時在場。本版只記錄接觸關係是否存在，不區分先後方向，也不賦予接觸率。
    └─

    回傳上三角矩陣W；W_ij>0者即為接觸圖的邊。
    """
    return _project(w, np.ones(len(w.mi), bool))          # 用全部分身點投影：〈$W_{ij}=|E_i\cap E_j|$〉


@spec("D-08")
def split_contacts(W, A):
    r"""將接觸分為緊密接觸與偶然接觸（條文見contacts）。

    符號對照：
        W ↔ $W_{ij}$：接觸權重
        A ↔ $\mathcal{K}$：熟識關係
        close ↔ $\mathcal{C}\cap\mathcal{K}$：緊密接觸
        casual ↔ $\mathcal{C}\setminus\mathcal{K}$：偶然接觸
    """
    close = W.multiply(A > 0).tocsr()                     # 〈$\mathcal{C}\cap\mathcal{K}$稱為緊密接觸〉
    casual = (W - close).tocsr()                          # 〈$\mathcal{C}\setminus\mathcal{K}$稱為偶然接觸〉
    close.eliminate_zeros()
    casual.eliminate_zeros()
    return close, casual


@spec("D-09")
def contact_degree(W):
    r"""接觸度d_i：每人一天內潛在暴露的相異人數，不含自己。

    ┌─ 規範 D-09
    │ **接觸度與超級節點。** $`d_i=|\{j\ne i:W_{ij}>0\}|`$，超級節點的集合為
    ┊ $`\{i:|\{j:d_j>d_i\}|<\varepsilon N\}`$。第$`i`$人的接觸者中，屬於緊密接觸與偶然接觸的人數（
    ┊ D-08），分別稱為緊密接觸度與偶然接觸度，兩者之和為$`d_i`$。接觸度相同者同時入選或同時不入選，
    ┊ 因此超級節點的人數可能多於$`\varepsilon N`$。
    └─

    W只存上三角，因此第i人的接觸者分布於第i列與第i行，須兩者相加。
    """
    B = (W > 0).astype(np.int64)                          # 〈$d_i=|\{j\ne i:W_{ij}>0\}|$〉
    return np.asarray(B.sum(0)).ravel() + np.asarray(B.sum(1)).ravel()


@spec("D-09")
def super_nodes(p, d):
    r"""超級節點的編號（條文見contact_degree）。

    符號對照：
        d ↔ $d_i$：接觸度
        greater ↔ $|\{j:d_j>d_i\}|$：接觸度嚴格大於自己的人數
        lim ↔ $\varepsilon N$：門檻；以有理數比較
    接觸度相同者必定同時入選或同時不入選，因此入選人數可能略多於ε·N。
    """
    greater = len(d) - np.searchsorted(np.sort(d), d, side="right")
    lim = dec(p.eps_super) * len(d)
    return np.flatnonzero([int(x) < lim for x in greater])      # 〈$|\{j:d_j>d_i\}|<\varepsilon N$〉


@spec("D-15")
def lockdown(w):
    r"""緊急狀態𝔾^E：禁止外出時，每個人只保留根分身點，其餘分身點全部停止。

    ┌─ 規範 D-15
    │ **緊急狀態。** 緊急狀態的網絡$`\mathbb{G}^{\text{E}}`$描述外出與活動全面禁止時的情形，每個人只
    ┊ 保留根分身點：$`\mathcal{M}^{\text{E}}=\{(i,e)\in\mathcal{M}:\lambda(i,e)=0\}`$，
    ┊ $`o^{\text{E}}_i=k^{\text{E}}_i=0`$，其餘各量不變。此時導師與照顧人員都已離開班級與單元，營業
    ┊ 家庭的員工、受托幼兒與顧客也都已離開，只剩同住者，故$`\mathbb{G}^{\text{E}}`$一般不滿足A-11、
    ┊ A-13與A-17；它描述的是限制措施之下的接觸，而不是另一個平日。
    └─

    回傳新的網絡，不改動傳入的網絡。
    """
    keep, zero = w.ml == 0, np.zeros(w.N, dtype=np.int64)
    return World(w.g, w.r, zero, zero, w.s, w.t, w.C, w.Q, w.mi[keep], w.me[keep], w.ml[keep])      # 〈$\mathcal{M}^{\text{E}}=\{(i,e)\in\mathcal{M}:\lambda(i,e)=0\}$〉、〈$o^{\text{E}}_i=k^{\text{E}}_i=0$〉
