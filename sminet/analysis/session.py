"""一次完整模擬的結果物件：生成、檢查、檢定與量測，供圖表與介面共用。"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from ..core import relations
from ..core.axioms import check
from ..core.generator import generate
from ..core.structure import fixed_count, place_count, random_count, shares
from .estimation import estimate
from .goodness import p_values
from .graph import bipartite_graph, topology

STAGES = ("生成網絡", "計算接觸關係", "檢查公理與分布", "建立NetworkX圖形", "計算拓撲指標")


@dataclass
class Session:
    """一個網絡及其全部導出量。導出量都由core與analysis的函式計算，本類別只負責保存，不含任何模型規則。"""
    params: object
    world: object
    seed: int | None
    lost: int
    trace: list | None
    fixed: np.ndarray = field(init=False)
    random: np.ndarray = field(init=False)
    count: np.ndarray = field(init=False)
    contacts: object = field(init=False)
    known: object = field(init=False)
    degree: np.ndarray = field(init=False)
    close_degree: np.ndarray = field(init=False)
    casual_degree: np.ndarray = field(init=False)
    supers: np.ndarray = field(init=False)
    lock_degree: np.ndarray = field(init=False)
    share: np.ndarray = field(init=False)
    axioms: dict = field(init=False)
    pvalues: dict = field(init=False)
    estimates: dict = field(init=False)
    graph: object = field(init=False)
    topology: dict = field(init=False)

    def analyse(self, progress=lambda stage, x: None):
        """依STAGES的次序計算全部導出量，並回報進度；回傳自己。"""
        p, w = self.params, self.world
        progress(1, 0.0)
        self.fixed, self.random, self.count = fixed_count(w), random_count(w), place_count(w)
        self.contacts, self.known = relations.contacts(w), relations.acquaintance(w)
        close, casual = relations.split_contacts(self.contacts, self.known)
        self.degree = relations.contact_degree(self.contacts)
        self.close_degree, self.casual_degree = relations.contact_degree(close), relations.contact_degree(casual)
        self.supers = relations.super_nodes(p, self.degree)
        self.lock_degree = relations.contact_degree(relations.contacts(relations.lockdown(w)))      # 緊急狀態（D-15）
        self.share = shares(p, w, 0)
        progress(2, 0.0)
        self.axioms, self.pvalues = check(p, w), p_values(p, w, self.seed)
        self.estimates = estimate(p, w, self.trace)
        progress(3, 0.0)
        self.graph = bipartite_graph(p, w)
        progress(4, 0.0)
        self.topology = topology(self.graph, w, self.contacts, self.degree)
        self.topology["緊急狀態（只留根分身點）平均接觸度"] = float(self.lock_degree.mean())
        progress(4, 1.0)
        return self


def run(params, population, seed, progress=lambda stage, x: None):
    """生成並分析一個網絡。progress(階段索引, 該階段進度)可拋出例外以中止。"""
    trace = []
    w, lost = generate(params, population, seed, trace, lambda x: progress(0, x))
    return Session(params, w, seed, lost, trace).analyse(progress)
