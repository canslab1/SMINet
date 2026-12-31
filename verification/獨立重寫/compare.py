#!/usr/bin/env python3
"""以相同的亂數種子，逐一比對原程式與只依論文寫成的exact.py。

執行：python verification/獨立重寫/compare.py；全部相同時結束碼為0
"""
import json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import exact
from sminet.core.generator import Infeasible, generate
from sminet.core.params import Params

CASES = [(n, s) for n in (1, 2, 3, 5, 8, 12, 20, 30, 100, 300, 1000) for s in range(40)] + [(n, s) for n in (3000, 10000) for s in range(12)]


def compare(a):
    """一組人口與種子的比對結果。"""
    try:
        w, lost = generate(Params(), *a)
    except Infeasible:
        w = None
    try:
        z = exact.generate(*a)[0]
    except exact.Infeasible:
        z = None
    if w is None or z is None:
        return "同為不可行" if w is None and z is None else f"可行性不同{a}"
    same = dict(age=w.g, role=w.r, out=w.o, k=w.k, capacity=w.C, quota=w.Q, person=w.mi, place=w.me, label=w.ml, lost=np.array(lost))
    bad = [k for k, v in same.items() if not np.array_equal(np.ravel(z[k]), np.ravel(v))]
    return f"不同{a}{bad}" if bad else "逐一相同"


if __name__ == "__main__":
    with Pool() as pool:
        out = Counter(pool.map(compare, CASES, chunksize=1))
    (HERE / "exact.json").write_text(json.dumps({"案例數": len(CASES), **out}, ensure_ascii=False, indent=1), "utf-8")
    print(len(CASES), dict(out))
    sys.exit(0 if set(out) <= {"逐一相同", "同為不可行"} else 1)
