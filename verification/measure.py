#!/usr/bin/env python3
"""第9節與第2.2節（六）所引用的比較與量測；耗時較長，且沒有通過與否的標準，因此與verify.py分開。

執行：python verification/measure.py
輸出：verification/量測結果.json；README所引用的數字由tools/check_results.py核對

    營業家庭        預設參數與「沒有家庭商店及居家工作室」的成對比較
    廣義固定場所    預設參數與「沒有宿舍、機構、托育、日照及安親補習」的成對比較
    小世界特性      一個10,000人網絡的拓撲指標
    容量供需        額滿比率的分布，以及不同人口出現未實現造訪的比例
    第三套實作      456組人口與種子的比對，範圍大於verify.py第12項
"""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")      # 行程已並行，避免線性代數函式庫再開執行緒
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from check_results import fingerprint
from sminet.analysis.session import run
from sminet.core import relations as derive
from sminet.core.generator import Infeasible, generate, pl_pmf
from sminet.core.params import CLINIC, DEPT, HOME, NONE, OPEN, REST, SHOP, Params
from sminet.core.structure import encode, place_count, public_type
from sminet.reference import clean_room

N = 10_000
p = Params()
ZERO = (0,) * 14
SETTINGS = {
    "預設": p,
    "無營業": replace(p, home_shop_p=0, studio_pc=0),                                # 保母家由托育比率決定，兩組都有
    "無廣義": replace(p, ltc_p=ZERO, jail_p=ZERO, dorm_p=0, cram_p=(0,) * 5, nursery_p=0, sitter_p=0, daycare_p=0),
}
PAIRED = [("預設", s) for s in range(24)] + [("無營業", s) for s in range(24)] + [("無廣義", s) for s in range(12)]
SMALL = {1000: 60, 3000: 200, 5000: 200, 10000: 100, 20000: 30}                      # 人口: 模擬次數，種子自5000起
CLEAN = [(n, s) for n in (1, 2, 3, 5, 8, 12, 20, 30, 100, 300, 1000) for s in range(40)] + [(3000, s) for s in range(12)] + [(10000, s) for s in range(4)]


def contact(a):
    """生成一個網絡，量測各類人的接觸度與家庭商店的顧客及員工數；沒有該類時為NaN。"""
    name, seed = a
    w, _ = generate(SETTINGS[name], N, seed)
    W = derive.contacts(w)
    d = derive.contact_degree(W)
    close = derive.contact_degree(derive.split_contacts(W, derive.acquaintance(w))[0])
    lock = derive.contact_degree(derive.contacts(derive.lockdown(w)))
    living = lambda m: np.isin(np.arange(w.N), w.mi[(w.ml == 0) & m[w.me]])          # 住在符合條件的場所者
    shop, studio, plain = living(w.t >= OPEN[0]), living(w.t == DEPT), living((w.t == NONE) & (w.s == HOME))
    guest = np.bincount(w.me[w.ml >= 3], minlength=w.M)
    staff = np.bincount(w.me[(w.ml == 1) | (w.ml == 2)], minlength=w.M)
    small = (w.t == NONE) & np.isin(w.s, (REST, SHOP, CLINIC)) & (w.Q <= p.home_staff)      # 條件與家庭商店相同的獨立小店
    at = lambda f, x, m: float(f(x[m])) if m.any() else float("nan")
    return {"平均接觸度": d.mean(), "接觸度中位數": np.median(d), "緊密接觸度": close.mean(), "緊急狀態": lock.mean(),
            "國小學生緊密接觸度": close[w.g == 1].mean(), "未外出者": d[w.o == 0].mean(),
            "家庭商店同住者中位數": at(np.median, d, shop), "居家工作室同住者中位數": at(np.median, d, studio), "一般家庭同住者中位數": at(np.median, d, plain),
            "家庭商店未外出者": at(np.mean, d, shop & (w.o == 0)), "每戶家庭商店顧客": at(np.mean, guest, w.t >= OPEN[0]),
            "獨立小店顧客": at(np.mean, guest, small), "每戶家庭商店員工": at(np.mean, staff, w.t >= OPEN[0]),
            "家庭商店戶數": int((w.t >= OPEN[0]).sum()), "居家工作室戶數": int((w.t == DEPT).sum())}


def full(seed):
    """一個網絡中額滿的開放場所比率，以及每人平均的隨機分身點數。"""
    w, _ = generate(p, N, seed)
    return float((place_count(w) == w.C)[public_type(w) >= OPEN[0]].mean()), float(w.k.mean())


def unrealised(a):
    """該網絡是否出現未實現的造訪。"""
    return generate(p, *a)[1] > 0


def world(_):
    """小世界特性所用的網絡指標，與介面顯示者相同。"""
    return {k: float(v) for k, v in run(p, N, 1).topology.items()}


def clean(a):
    """比對主程式與第三套實作；回傳「相同」、「同為不可行」或不同之處。"""
    try:
        G = clean_room.generate(*a)[0]
    except clean_room.Infeasible:
        G = None
    try:
        w, lost = generate(p, *a)
    except Infeasible:
        w = None
    if G is None or w is None:
        return "同為不可行" if G is None and w is None else f"可行性不同{a}"
    t = encode(w)
    same = all(t[k].values.tolist() == [list(x) for x in G[k]] for k in t) and lost == G["lost"] \
        and derive.contact_degree(derive.contacts(w)).tolist() == list(clean_room.degree(G)) \
        and derive.contact_degree(derive.contacts(derive.lockdown(w))).tolist() == list(clean_room.lockdown_degree(G))
    return "相同" if same else f"不同{a}"


def paired(rows, a, b, seeds):
    """設定a與b各項量測的平均與標準誤，以及成對差異（a－b）的平均與標準誤。"""
    out = {}
    for k in rows[a, 0]:
        x, y = (np.array([rows[n, s][k] for s in range(seeds)], float) for n in (a, b))
        cell = lambda v: [round(float(v.mean()), 4), round(float(v.std(ddof=1) / seeds ** .5), 4)] if np.isfinite(v).all() else None
        out[k] = {a: cell(x), b: cell(y), "差": cell(x - y)}
    return out


def main():
    """並行執行全部量測並寫出結果檔。"""
    t0 = time.time()
    with Pool() as pool:                                  # 耗時較長者先送出，縮短總時間
        one = pool.map_async(world, [0])
        big = pool.map_async(contact, PAIRED, chunksize=1)
        cmp = pool.map_async(clean, CLEAN[::-1], chunksize=1)
        ful = pool.map_async(full, range(100), chunksize=2)
        jobs = {n: pool.map_async(unrealised, [(n, 5000 + s) for s in range(c)], chunksize=2) for n, c in SMALL.items()}
        rows = dict(zip(PAIRED, big.get()))
        rate = {str(n): [sum(h.get()), SMALL[n]] for n, h in jobs.items()}
        share, mean_k = np.array(ful.get()).T
        same, topo = cmp.get(), one.get()[0]
    c = np.arange(p.c_min, p.c_max + 1)
    jobs_of = np.minimum(np.minimum(c, p.q_cap), np.maximum(1, np.ceil(p.staff_rate * c - 1e-12)))
    small = pl_pmf(p.beta, p.c_min, p.c_max) * (jobs_of <= p.home_staff)
    result = {
        "程式指紋": fingerprint(), "人口": N,
        "營業家庭": paired(rows, "預設", "無營業", 24),
        "廣義固定場所": paired(rows, "預設", "無廣義", 12),
        "小店只有1個職位的比率": round(float(small[jobs_of == 1].sum() / small.sum()), 4),
        "小世界特性": topo,
        "容量供需": {"額滿比率中位數": round(float(np.median(share)), 4), "額滿比率第5與95百分位": [round(float(x), 4) for x in np.percentile(share, (5, 95))],
                 "每人隨機分身點數": round(float(mean_k.mean()), 4), "每人理論供給": round(float(p.venue_pc * (pl_pmf(p.beta, p.c_min, p.c_max) * (c - jobs_of)).sum()), 4),
                 "出現未實現造訪的次數與模擬次數": rate},
        "第三套實作": {"案例數": len(same), "相同": same.count("相同"), "同為不可行": same.count("同為不可行"), "其他": [x for x in same if x not in ("相同", "同為不可行")]},
    }
    (OUT / "量測結果.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"總耗時{time.time() - t0:.0f}秒")
    return 1 if result["第三套實作"]["其他"] else 0


if __name__ == "__main__":
    sys.exit(main())
