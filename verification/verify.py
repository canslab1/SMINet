#!/usr/bin/env python3
"""README規範、程式註解與程式三者一致性的自動驗證。

執行：python verification/verify.py
輸出：verification/驗證報告.md、verification/驗證結果.json；全部通過時結束碼為0

    第1項      條號、參數表、角色表、基本集合與代碼、註解與執行流程，和README逐一比對
    第2項      參數合法性與定義域的反例
    第3～5項   公理：窮舉、獨立性、隨機擾動，由兩套判定互相比對
    第6項      生成程序：core與oracle以同一亂數流逐元素比對，含極端但合法的參數
    第7項      定理T-01～T-17，以及以刻意的錯誤確認檢驗有效
    第8～10項  抽樣是否服從條文所定的分布與機率
    第11項     注入錯誤，確認檢測本身有效
    第12項     與第三方僅憑條文寫成的clean_room比對
    第13項     描述性量測
"""
import io, json, math, os, re, shutil, subprocess, sys, tempfile, time
os.environ.setdefault("OMP_NUM_THREADS", "1")      # 行程已並行，避免線性代數函式庫再開執行緒
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
from dataclasses import replace
from fractions import Fraction as Fr
from itertools import combinations, permutations, product
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import sync_spec
from check_results import fingerprint
from sminet.analysis.estimation import estimate
from sminet.analysis.goodness import p_values
from sminet.analysis.session import STAGES, run
from sminet.core import relations as derive
from sminet.core.registry import REGISTRY
from sminet.core.params import *
from sminet.reference import oracle as O
from sminet.core import params as constants
from sminet.core.structure import (COLUMNS, World, decode, encode, fixed_count, kmax, place_count, public_capacity, public_type, random_count, resident_count,
                                   shares, visit_target)
from sminet.core.axioms import AXIOMS, check, violated
from sminet.core import generator as gen
from sminet.core.generator import (Infeasible, backbone, dtn_pmf, generate, inv, pl_pmf, team_pmf, g_attach, g_ages,
                          g_departments, g_fixed_count, g_households, g_students, g_venues, _world)

SPEC = ROOT / "README.md"
p = Params()
R, THEOREMS = {}, {}
# 差分測試之參數組：預設值，以及五組專門觸發邊界行為的壓力參數；第五組使各種居住、照顧與營業家庭都大量出現，第六組則有大量由保母照顧的幼兒
PSETS = [p,
         replace(p, venue_pc=0.01, staff_rate=0.5),
         replace(p, class_size=(3, 4, 5, 6, 7.5), fw_share=0.3, gamma=2.0, delta=0.5, solo_elder=0.9),
         replace(p, sd=(0, 0, 1.0, 1.0, *[0] * 9), beta=3.0, dept_guest=0, venue_pc=0.02, bud_energy=(3, 10, 10, 9, 44, 4, 3, 3, 6, 6, 3, 10, 3)),
         replace(p, ltc_p=(*[0] * 13, 0.3), jail_p=(*[0] * 3, *[0.1] * 11), dorm_p=0.8, cram_p=(0, 0.5, 0.9, 0.9, 0), nursery_p=0.4, sitter_p=0.4,
                 daycare_p=0.5, unit_size=(2.5, 3, 4, 6, 2, 1, 3), venue_pc=0.05, home_shop_p=0.9, studio_pc=0.05),
         replace(p, age_w=(30, 1, 1, 2, 3, *[7] * 8, 7), stu_p=(0, *p.stu_p[1:]), nursery_p=0.1, sitter_p=0.8, unit_size=(4, 6, 10, 15, 5, 4, 8), home_shop_p=0.5, studio_pc=0.03)]


def theorem(i):
    """登錄條號i的檢驗函式。函式以(網絡, 對照結構, 參數)呼叫，不需要網絡的定理以*_忽略引數；回傳是否成立。"""
    def deco(f):
        THEOREMS[i] = f
        return f
    return deco


def record(key, ok, **info):
    """記錄一項檢測的結果與量測值，並即時輸出。"""
    R[key] = {"pass": bool(ok), **info}
    print(("通過" if ok else "失敗"), key, {k: v for k, v in info.items() if len(str(v)) < 160}, flush=True)


# ============ 1. 規範文件與程式的條號、參數對應 ============
def t_trace():
    """第1項：README與程式的條號、參數表、角色表及註解逐一比對。"""
    txt = SPEC.read_text("utf-8")
    ids = re.findall(r"\*\*\[([DAVGTR]-\d\d)\]", txt)
    defined, dup = set(ids), sorted({i for i in ids if ids.count(i) > 1})
    code = set(REGISTRY) | set(THEOREMS)
    doc_code = {i for i in defined if i[0] in "DAVGT"}
    refs = set(re.findall(r"(?<![A-Za-z0-9-])([DAVGTR]-\d\d)(?!\d)", txt))     # \b在中文字旁不成立，故用環視
    record("1a 條號一一對應", doc_code == code and not dup and refs <= defined, 規範條數=len(doc_code), 程式條數=len(code),
           僅規範=sorted(doc_code - code), 僅程式=sorted(code - doc_code), 重複=dup, 懸空引用=sorted(refs - defined))
    doc = {}
    for name, val in re.findall(r"^\|[^|\n]*\|\s*`(\w+)`\s*\|\s*`([^`]+)`\s*\|", txt, re.M):
        doc[name] = json.loads(val)
    norm = lambda x: [norm(y) for y in x] if isinstance(x, (list, tuple)) else float(x)
    code_p = param_values(p)
    diff = [k for k in code_p if k not in doc or norm(doc[k]) != norm(code_p[k])]
    record("1b 參數表逐格相等", not diff and set(doc) == set(code_p), 參數個數=len(code_p), 不一致=diff,
           多餘=sorted(set(doc) - set(code_p)))
    part = txt.split("<!--角色表-->")[-1].split("表2只列出")[0]
    rows = re.findall(r"^\|\s*(\w+)（([^）|]*)）\s*\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|", part, re.M)
    bad = []
    zh = {n: j for j, n in enumerate(TYPES)}
    for role, name, t0, t1, t2, om, ga in rows:
        r = ROLES.index(role)
        S = lambda c: tuple(sorted(zh[x] for x in re.findall(r"[a-z]+", c)))
        expand = lambda c: tuple(sorted(sum(([DEPT, *OPEN] if x == "work" else [zh[x]] for x in re.findall(r"[a-z]+", c)), [])))
        lo, hi = map(int, re.findall(r"\d+", ga))
        if (name != ROLE_ZH[r] or expand(t0) != p.fixed_types(r, 0) or expand(t1) != p.fixed_types(r, 1) or expand(t2) != p.fixed_types(r, 2) or S(om) != p.random_types(r)
                or tuple(range(lo, hi + 1)) != p.role_bands(r)):
            bad.append(role)
    record("1c 角色模板表相等", len(rows) == NR and not bad, 列數=len(rows), 不一致=bad)
    info, bad = sync_spec.check()                         # 條文區塊逐字相同、可還原README、引文與符號皆有出處
    record("1d 註解與規範一致且可互轉", not bad, **info, 不一致=bad)


def set_pairs(txt, c):
    """第3.1節的集合與界線、第3.3節的陣列次序，以及D-14的代碼與欄位：{項目: (README所載, 程式所用)}。

    這些常數由core與oracle共用，兩者一起出錯時，差分測試不會發現，因此必須直接與README比對。c為params模組或其副本。
    """
    part = lambda a, b: txt.split(a, 1)[1].split(b, 1)[0]
    names = lambda s: re.findall(r"[a-z]+", s)
    s31, s33, d14 = part("### 3.1 ", "### 3.2 "), part("### 3.3 ", "### 3.4 "), part("**[D-14]", "### 8.2 ")
    of = lambda codes: [c.TYPES[e] for e in codes]
    rows = [re.search(rf"^\| {k}.*\| ([^|]+) \|$", s31, re.M)[1] for k in c.CATEGORY_ZH]
    kinds = [re.findall(r"([a-z]+)（([^，）]+)", x) for x in rows]                  # [(型別, 中文名稱), …]，依四個類別
    label = {k: v for x in kinds for k, v in x}
    business = re.split("、|與", re.search(r"依序代表(.+?)；", s31)[1])               # 第一項為「居家托育（保母家）」
    label["sitter"], business[0] = re.fullmatch(r"(.+)（(.+)）", business[0]).groups()
    ages = re.findall(r"(\d+)–(\d+)", re.search(r"依序為(.+?)歲", s31)[1])
    last, top = map(int, re.search(r"直到第(\d+)組的(\d+)歲以上", s31).groups())
    bands = [f"{a}-{b}" for a, b in ages] + [f"{a}-{a + 4}" for a in range(int(ages[-1][1]) + 1, top, 5)] + [f"{top}+"]
    group = lambda x: re.findall(r"\\text\{(\w+)\}", re.search(rf"\\mathcal\{{{x}\}}=\\\{{(.+?)\\\}}", s31)[1])
    adult, age = map(int, re.search(r"成年，是指年齡組不小於(\d+)，即(\d+)歲以上", s31).groups())
    listed = lambda n: re.search(rf"若有{n}個元素，依(.+?)排列", s33)[1]
    return {
        "家庭類": ([k for k, _ in kinds[0]], of(c.RESIDENCE)),
        "開放場所": ([k for k, _ in kinds[3]], of(c.OPEN)),
        "四個類別": ({k: j for j, x in enumerate(kinds) for k, _ in x}, {n: j for n, j in zip(c.TYPES, c.CATEGORY) if n != "sitter"}),
        "須有負責人的單元": (group("U"), of(c.STAFFED)),
        "營業別": (group("B"), of(c.BUSINESS)),
        "型別名稱": (label, dict(zip(c.TYPES, c.TYPE_ZH))),
        "營業家庭名稱": (business, [c.BUSINESS_ZH[e] for e in c.BUSINESS]),
        "年齡組": ((bands, last), (list(c.BANDS), c.ELDER)),
        "成年": ((adult, f"{age}-"), (c.ADULT, c.BANDS[c.ADULT].split("-")[0] + "-")),
        "宿舍最低年齡組": (int(re.search(r"\\text\{dorm\}\\Rightarrow g_i\\ge(\d+)", txt)[1]), c.YOUTH),
        "單元次序": (names(listed(7)), of(c.UNITS)),
        "學制次序": (re.search(r"（(.+)）", listed(5))[1].split("、"), list(c.LEVELS)),
        "角色代碼": (re.search(r"依序為(CH.+?OW)；", d14)[1].split("、"), list(c.ROLES)),
        "型別代碼": (re.search(r"依序為(home.+?mall)；", d14)[1].split("、"), list(c.TYPES)),
        "居家托育代碼": (int(re.search(r"`type`不得為(\d+)", d14)[1]), c.SITTER),
        "營業別代碼": (list(map(int, re.findall(r"\d+", re.search(r"即([\d、或]+)，沒有營業者", d14)[1]))), list(c.BUSINESS)),
        "沒有營業": (int(re.search(r"沒有營業者為(−?\d+)", d14)[1].replace("−", "-")), c.NONE),
        "資料表欄位": ({k: v.split(", ") for k, v in re.findall(r"`(\w+)\(([^)]+)\)`存放", d14)}, {k: list(v) for k, v in COLUMNS.items()}),
    }


SET_FAULTS = {      # 刻意改錯的常數，用來確認上述比對有效
    "成年改為15歲": dict(ADULT=3), "長者改為第12組": dict(ELDER=12), "宿舍最低年齡組改為2": dict(YOUTH=2),
    "對調兩個型別的名稱": dict(TYPES=tuple({"museum": "gym", "gym": "museum"}.get(x, x) for x in TYPES)),
    "對調兩個型別的中文名稱": dict(TYPE_ZH=tuple({"博物館": "運動場館", "運動場館": "博物館"}.get(x, x) for x in constants.TYPE_ZH)),
    "家庭類少了矯正舍房": dict(RESIDENCE=(HOME, DORM, LTC)), "負責人單元少了日照中心": dict(STAFFED=(LTC, JAIL, CRAM, NURSERY)),
    "營業別少了診所": dict(BUSINESS=constants.BUSINESS[:-1]), "單元次序對調": dict(UNITS=(LTC, DORM, *constants.UNITS[2:])),
    "角色次序對調": dict(ROLES=(ROLES[1], ROLES[0], *ROLES[2:]))}


def t_sets():
    """第1f項：README與程式共用的集合、代碼次序及年齡界線逐項比對，並以刻意改錯的常數確認比對有效。"""
    txt = SPEC.read_text("utf-8")
    pairs = set_pairs(txt, constants)
    bad = {k: v for k, v in pairs.items() if v[0] != v[1]}
    missed = [k for k, v in SET_FAULTS.items() if all(a == b for a, b in set_pairs(txt, SimpleNamespace(**{**vars(constants), **v})).values())]
    record("1f 基本集合、代碼與年齡界線相等", not bad and not missed, 項目數=len(pairs), 不一致=bad,
           刻意改錯被發現=f"{len(SET_FAULTS) - len(missed)}/{len(SET_FAULTS)}", 未發現=missed)


def t_flow():
    """實際執行generate，記錄函式呼叫次序與所用亂數流，與README表4逐列比對。"""
    doc = [(int(n), f, tuple(re.findall(r"G-\d\d", c)), tuple(map(int, re.findall(r"\d+", s))))
           for n, f, c, s in re.findall(r"^\| (\d+) \| `(\w+)` \| ([^|]+) \| ([^|]+) \|", SPEC.read_text("utf-8").split("<!--區塊:執行流程-->")[1].split("<!--/區塊-->")[0], re.M)]
    calls, old = [], {k: getattr(gen, k) for k in dir(gen) if re.fullmatch(r"g_\w+|stream", k)}

    def wrap(name, f):
        def g(*a, **k):
            if name == "stream":
                calls[-1][1].append(a[1])
            else:
                calls.append((name, []))
            return f(*a, **k)
        return g
    try:
        for k, f in old.items():
            setattr(gen, k, wrap(k, f))
        a = gen.generate(p, 500, 1)
    finally:
        for k, f in old.items():
            setattr(gen, k, f)
    clause = {k: tuple(i for i, v in REGISTRY.items() if any(x.split(".")[-1] == k for x in v)) for k in old}
    steps = [(n, f, clause[f], tuple(s)) for n, (f, s) in enumerate(calls, 1)]
    same = a[0] == generate(p, 500, 1)[0]                 # 記錄過程不得影響結果
    seen = []
    run(p, 100, 1, lambda stage, x: seen.append(stage))   # 應用程式的階段次序
    stages = [STAGES[i] for i in dict.fromkeys(seen)] == list(STAGES) and seen == sorted(seen) and "、".join(STAGES) in SPEC.read_text("utf-8")
    record("1e 執行流程與表4相同", steps == doc and same and stages and len(doc) == 16, 步驟數=len(steps), 亂數流數=sum(len(s) for *_, s in steps), 應用程式階段=len(STAGES),
           不一致=[(x, y) for x, y in zip(steps, doc) if x != y])


# ============ 2. 參數合法性：每一條件皆有反例 ============
SIZED = ("age_w", "stu_p", "emp_p", "level_w", "class_size", "team_w", "team_rng", "type_w", "type_rng", "out_p", "mu", "sd", "f_lo", "f_hi",
         "w_time", "w_energy", "w_money", "bud_energy", "bud_money", "alpha", "w_rand", "q_min", "ltc_p", "jail_p", "cram_p", "unit_size")      # V-01規定長度的26個陣列


def t_valid():
    """第2項：預設參數合法；每一條合法性條件都有反例，且反例由該條文攔下；定義域之外的輸入一律拒絕。"""
    at = lambda v, j, x: tuple(x if a == j else y for a, y in enumerate(v))
    leaf = lambda v, x: (leaf(v[0], x), *v[1:]) if isinstance(v, tuple) else x      # 以x取代參數的第一個數值
    neg = {"V-01": [replace(p, solo_elder=1.2), replace(p, out_child=1.1), replace(p, hh_w=(-1, 2)), replace(p, hh_w=()), replace(p, age_w=(0,) * 14),
                    *(replace(p, **{a: getattr(p, a) + getattr(p, a)[-1:]}) for a in SIZED), *(replace(p, **{a: getattr(p, a)[:-1]}) for a in SIZED),
                    replace(p, level_w=at(p.level_w, 0, (1, 0, 0, 0))), replace(p, type_rng=at(p.type_rng, 0, (10,))),
                    *(replace(p, **{k: leaf(v, x)}) for k, v in param_values(p).items() for x in (math.nan, math.inf, "1", 10 ** 400, True, 1e13, 1e-13, (1, 2))),
                    *(replace(p, **{k: leaf(getattr(p, k), 10.5)}) for k in ("f_lo", "f_hi", "c_min", "c_max", "q_cap", "home_staff", "dept_guest", "team_rng", "type_rng")),
                    replace(p, eps_super=1.5), replace(p, nursery_p=0.6, sitter_p=0.5), replace(p, ltc_p=at(p.ltc_p, 13, 0.9), jail_p=at(p.jail_p, 13, 0.2)),
                    *(replace(p, **{k: 1.1}) for k in ("dorm_p", "daycare_p", "home_shop_p")), replace(p, w_time=(12,) * 8), replace(p, dept_guest=10 ** 19), replace(p, c_max=10 ** 7)], "V-02": [replace(p, c_max=1100), replace(p, c_min=9)],
           "V-03": [replace(p, mu=at(p.mu, FW, 2.5)), replace(p, stu_p=at(p.stu_p, 7, 0.1)),
                    replace(p, stu_p=at(p.stu_p, 1, 0.9)), replace(p, emp_p=at(p.emp_p, 2, 0.1)), replace(p, f_hi=at(p.f_hi, WK, 4)),
                    replace(p, f_lo=at(p.f_lo, ST, 1)), replace(p, f_lo=at(p.f_lo, TE, 1)), replace(p, out_p=at(p.out_p, TE, 0.9)), replace(p, mu=at(p.mu, WK, 40)),
                    replace(p, sd=at(p.sd, ST, 0.5)), replace(p, mu=at(p.mu, ST, 3)), replace(p, f_lo=at(p.f_lo, NU, 1), mu=at(p.mu, NU, 1)), replace(p, f_lo=at(p.f_lo, CG, 1)),
                    replace(p, out_p=at(p.out_p, CG, 0.9)), replace(p, out_p=at(p.out_p, IN, 0.1)), replace(p, cram_p=at(p.cram_p, 0, 0.1)), replace(p, cram_p=at(p.cram_p, 4, 0.1)),
                    replace(p, ltc_p=at(p.ltc_p, 2, 0.1)), replace(p, jail_p=at(p.jail_p, 0, 0.1)), replace(p, level_w=at(p.level_w, 2, (0, 0, 1, 0, 1)))],
           "V-04": [replace(p, w_rand=(9, 1, 1)), replace(p, w_time=at(p.w_time, SE, (0,))), replace(p, q_min=(0, 1, 1)),
                    replace(p, w_energy=at(p.w_energy, WK, (2, 12, -12))), replace(p, w_energy=at(p.w_energy, SE, (0,))), replace(p, bud_energy=at(p.bud_energy, WK, 23.5)), replace(p, bud_money=at(p.bud_money, EL, -1)), replace(p, bud_money=at(p.bud_money, CH, 2)), replace(p, q_min=(1e-9, 1e-9, 1e-9))],
           "V-05": [replace(p, delta=0.0), replace(p, q_cap=20), replace(p, beta=0),
                    replace(p, team_rng=((1, 1), (2, 9), (9, 29))), replace(p, team_rng=((0, 1), (2, 9), (10, 29))),
                    replace(p, dept_guest=-1), replace(p, c_min=0), replace(p, venue_pc=0), replace(p, class_size=at(p.class_size, 2, 0.5)), replace(p, unit_size=at(p.unit_size, 5, 0.5)), replace(p, venue_pc=11), replace(p, sd=at(p.sd, WK, 1e7)), replace(p, gamma=-0.1),
                    replace(p, gamma=400.0), replace(p, gamma=200.0, delta=0.01), replace(p, beta=400.0), replace(p, alpha=at(p.alpha, WK, 1200.0)),
                    replace(p, studio_pc=11), replace(p, studio_pc=-0.1), replace(p, home_staff=0), replace(p, home_staff=30), replace(p, team_w=(0, 0, 1)), replace(p, team_w=(1e-6, 0, 1))]}
    base = not violations(p)
    kill = {(k, j): k in violations(q) for k, v in neg.items() for j, q in enumerate(v)}      # 每個反例都必須由其所屬條文攔下
    record("2 參數合法性V-01～V-05", base and all(kill.values()), 預設值合法=base, 反例被攔截=f"{sum(kill.values())}/{len(kill)}", 未攔截=[k for k, x in kill.items() if not x])
    dom = []
    wrong = ((0, 1), (-3, 1), (2.5, 1), (100.0, 1), (True, 1), ("100", 1), (None, 1), (math.inf, 1), (100, -1), (100, 1.5), (100, "3"), (100, True), (100, None))
    for N, s in wrong:      # 定義域之外一律回報錯誤（README第6.2節）
        try:
            generate(p, N, s)
            dom.append((N, s))
        except ValueError:
            pass
    record("2b 生成程序的定義域", not dom, 域外輸入=len(wrong), 未拒絕=dom)


# ============ 3. 有界窮舉：所有2人3場所結構 ============
REST = OPEN[0]
CFG = [(ty, ro, ca, k, o, (None, 0, 1, 3)) for ty in ((HOME, HOME, REST), (HOME, DEPT, REST), (HOME, CLASS, REST))
       for ro in ((WK, HM), (TE, ST), (EL, SE), (WK, WK), (HM, EL))
       for ca in (((2, 2), (2, 2), (1, 1)), ((1, 1), (1, 1), (2, 1)), ((2, 2), (3, 1), (1, 0)))
       for k, o in (((0, 0), (1, 1)), ((1, 1), (1, 1)), ((0, 1), (0, 1)))]
# 第二批含標籤2（第二固定分身點）
CFG += [(ty, ro, ca, (0, 0), (1, 1), (None, 0, 1, 2)) for ty in ((HOME, DEPT, REST), (HOME, CLASS, DEPT), (HOME, DEPT, DEPT))
        for ro in ((WK, WK), (TE, WK), (TE, ST))
        for ca in (((2, 2), (2, 2), (2, 1)), ((1, 1), (2, 2), (2, 2)), ((2, 2), (3, 1), (1, 1)))]
# 第三批含家庭以外的居住場所、照顧單元與安親補習班
CFG += [(ty, ro, ca, (0, 0), o, (None, 0, 1, 2)) for ty in ((HOME, DORM, CLASS), (HOME, LTC, NURSERY), (HOME, CLASS, CRAM), (HOME, DORM, DAYCARE))
        for ro in ((TE, ST), (IN, CG), (CG, ST), (CG, NU), (CG, DC))
        for ca in (((2, 2), (1, 1), (2, 2)), ((1, 1), (2, 2), (1, 1)))
        for o in ((1, 1), (0, 1))]
CFG = [(*c, (NONE, NONE, NONE)) for c in CFG]
# 第四批含營業家庭；最後一種把營業別放在不容許的場所
CFG += [((HOME, HOME, REST), ro, ca, (0, 0), (1, 1), lab, tau) for tau in ((SHOP, NONE, NONE), (DEPT, NONE, NONE), (SITTER, NONE, NONE), (NONE, NONE, SHOP))
        for ro in ((OW, WK), (OW, HM), (OW, NU), (OW, FW), (OW, OW), (WK, HM))
        for ca, lab in ((((2, 2), (1, 1), (2, 1)), (None, 0, 1, 2)), (((3, 1), (1, 1), (2, 1)), (None, 0, 1, 3)))]
CFG += [((HOME, HOME, REST), ro, ((3, 1), (1, 1), (2, 1)), (1, 1), (1, 1), (None, 0, 1, 3), (SHOP, NONE, NONE)) for ro in ((OW, WK), (OW, HM), (OW, FW))]
UNREACH = ["A-10", "A-15"]      # 窮舉所用的容量設定皆合法且k≤1，故此二條不可能違反；改由第4、5項涵蓋
AGE = {WK: 5, FW: 5, HM: 5, TE: 5, ST: 3, EL: 13, SE: 13, NU: 0, DC: 13, IN: 13, CG: 5, OW: 5}


def _exh(c):
    """窮舉一組設定下的全部標籤組合，統計兩套判定不一致與定理反例的個數。"""
    ty, ro, ca, k, o, labels, tau = c
    n = mism = models = thm = 0
    pairs = [(i, e) for i in range(2) for e in range(3)]
    seen = {}
    for labs in product(labels, repeat=6):
        M = [(i, e, l) for (i, e), l in zip(pairs, labs) if l is not None]
        w = _world([AGE[x] for x in ro], ro, o, k, ty, tau, [a for a, _ in ca], [b for _, b in ca], M)
        G = O.from_world(w)
        a, b = check(p, w), O.axioms(p, G)
        n += 1
        mism += a != b
        for x in violated(a):
            seen[x] = seen.get(x, 0) + 1
        if all(b.values()):
            models += 1
            thm += not struct_theorems(w, G)
    return n, mism, models, thm, seen


def struct_theorems(w, G, p=p):
    """可對單一網絡直接檢驗的9條定理是否全部成立。"""
    return all(THEOREMS[t](w, G, p) for t in ("T-01", "T-02", "T-03", "T-04", "T-07", "T-08", "T-13", "T-15", "T-16"))


def t_exhaustive(pool):
    """第3項：窮舉2人3場所的結構，比對兩套公理判定，並檢驗定理。"""
    h = pool.map_async(_exh, CFG, chunksize=1)
    yield
    out = h.get()
    n, mism, models, thm = (sum(x[j] for x in out) for j in range(4))
    seen = {}
    for x in out:
        for k, v in x[4].items():
            seen[k] = seen.get(k, 0) + v
    record("3 有界窮舉", mism == 0 and thm == 0 and models > 0 and set(AXIOMS) - set(seen) == set(UNREACH), 結構總數=n, 兩套判定不一致=mism, 滿足全部公理=models,
           定理反例=thm, 曾被違反的公理數=len(seen), 此規模下不可能違反=UNREACH)


# ============ 4. 公理獨立性：逐條只違反一條的見證結構 ============
def base_world():
    """滿足全部公理的11人11場所基準結構，含一名住宿生（第7人）、一名機構住民（第8人），以及一戶家庭商店（第10場所）：
    第10人為自家經營者，第4人為員工，第0人為顧客。見證公理的一致性。"""
    d = dict(g=[5, 5, 13, 13, 6, 3, 6, 4, 13, 5, 6], r=[WK, HM, SE, EL, WK, ST, TE, ST, IN, CG, OW], o=[1] * 8 + [0, 1, 1], k=[2] + [1] * 7 + [0, 1, 1],
             s=[HOME] * 4 + [DEPT, CLASS, REST, REST, DORM, LTC, HOME], t=[NONE] * 10 + [SHOP],
             C=[4, 1, 2, 1, 4, 3, 2, 12, 1, 2, 5], Q=[4, 1, 2, 1, 3, 3, 1, 1, 1, 2, 2],
             M={(10, 10): 0, (4, 10): 2, (0, 10): 4, (0, 0): 0, (1, 0): 0, (5, 0): 0, (9, 0): 0, (2, 1): 0, (3, 2): 0, (4, 2): 0, (6, 3): 0, (7, 8): 0, (8, 9): 0, (0, 4): 1, (4, 4): 1,
                (5, 5): 1, (7, 5): 1, (6, 5): 1, (9, 9): 1, **{(i, 7): 3 for i in range(11) if i != 8}})
    return d


def build(d):
    """將字典形式的結構轉為World。"""
    return _world(d["g"], d["r"], d["o"], d["k"], d["s"], d["t"], d["C"], d["Q"], [(i, e, l) for (i, e), l in d["M"].items()])


def witnesses():
    """由基準結構各做一處修改，得到18個恰好只違反一條公理的結構；見證公理的獨立性。"""
    W = {}
    def mk(name, f):
        d = base_world()
        f(d)
        W[name] = build(d)
    def f(d): del d["M"][0, 4]; d["M"][0, 3] = 0; d["C"][3] = d["Q"][3] = 2
    mk("A-01", f)
    mk("A-02", lambda d: d["M"].update({(0, 6): 3}))
    mk("A-03", lambda d: d["s"].__setitem__(1, DEPT))
    def f(d): del d["M"][5, 5]; d["M"][5, 4] = 1
    mk("A-04", f)
    mk("A-05", lambda d: d["M"].update({(0, 4): 2}))
    mk("A-06", lambda d: d["M"].pop((5, 5)))
    def f(d): del d["M"][1, 7]; d["M"][1, 4] = 3
    mk("A-07", f)
    mk("A-08", lambda d: d["M"].update({(1, 7): 4}))
    mk("A-09", lambda d: d["Q"].__setitem__(4, 1))
    mk("A-10", lambda d: d["Q"].__setitem__(7, 13))
    def f(d): d["C"][2] = d["Q"][2] = 3
    mk("A-11", f)
    def f(d): d["g"][2] = 0; d["r"][2] = CH
    mk("A-12", f)
    def f(d): d["s"].append(CLASS); d["t"].append(NONE); d["C"].append(1); d["Q"].append(0)
    mk("A-13", f)
    mk("A-14", lambda d: d["g"].__setitem__(1, 13))
    mk("A-15", lambda d: d["k"].__setitem__(1, 20))
    def f(d):
        for i in (1, 2, 3):
            del d["M"][i, 7]; d["M"][i, 6] = 3
    mk("A-16", f)
    mk("A-17", lambda d: (d["o"].__setitem__(3, 0), d["k"].__setitem__(3, 1)))
    mk("A-18", lambda d: d["r"].__setitem__(1, OW))
    return W


def clean_module():
    """載入第三套實作clean_room。以檔案路徑載入，因此不與本專案的其他模組共用任何內容。"""
    import importlib.util
    m = importlib.util.spec_from_file_location("clean", ROOT / "sminet" / "reference" / "clean_room.py")
    c = importlib.util.module_from_spec(m)
    m.loader.exec_module(c)
    return c


def clean_violated(c, w):
    """第三套實作c對網絡w判定為違反的條號。它只使用表3的預設參數。"""
    return tuple(k for k, v in c.axioms({n: x.values.tolist() for n, x in encode(w).items()}).items() if v is False)


def clause_witnesses():
    """由基準結構各加一處修改，得到只因單一子句而違反公理的結構：(說明, 應違反的公理, 結構)。用來確認A-11、A-14與A-17的每個子句都有作用。"""
    out = []
    def mk(name, axiom, f):
        d = base_world()
        f(d)
        out.append((name, axiom, build(d)))
    def person(d, r, o, *links):
        """加入一名30–34歲、住在新家庭的r角色；links為其餘分身點(場所, 標籤)。"""
        i = len(d["g"])
        for a, v in (("g", 6), ("r", r), ("o", o), ("k", 0), ("s", HOME), ("t", NONE), ("C", 1), ("Q", 1)):
            d[a].append(v)
        d["M"].update({(i, len(d["s"]) - 1): 0, **{(i, e): x for e, x in links}})
        return i
    def place(d, s, c):
        """加入一個型別為s、容量與名額皆為c的場所，回傳其編號。"""
        for a, v in (("s", s), ("t", NONE), ("C", c), ("Q", c)):
            d[a].append(v)
        return len(d["s"]) - 1
    mk("機構住民外出", "A-17", lambda d: (d["o"].__setitem__(8, 1), d["k"].__setitem__(8, 1)))
    mk("教師未到場", "A-17", lambda d: person(d, TE, 0))
    mk("照顧人員未到場", "A-17", lambda d: person(d, CG, 0))
    mk("長照寢室沒有住民", "A-11", lambda d: person(d, CG, 1, (place(d, LTC, 1), 1)))
    def f(d):
        e = place(d, CRAM, 2)
        person(d, CG, 1, (e, 1))
        d["M"][7, e] = 2
    mk("住宿生參加補習", "A-14", f)
    mk("住宿生未滿15歲", "A-14", lambda d: d["g"].__setitem__(7, 2))
    return out


def t_independence():
    """第4項：基準結構滿足全部公理，每條公理都有只違反它的見證，且A-11、A-14與A-17的子句各有見證。三套實作的判定都必須相同。"""
    b = build(base_world())
    ok0 = all(check(p, b).values()) and all(O.axioms(p, O.from_world(b)).values())
    res = {k: (violated(check(p, w)), tuple(x for x, v in O.axioms(p, O.from_world(w)).items() if v is False))
           for k, w in witnesses().items()}
    good = [k for k, (x, y) in res.items() if x == y == (k,)]
    sub = [(n, a, violated(check(p, w)), tuple(x for x, v in O.axioms(p, O.from_world(w)).items() if v is False)) for n, a, w in clause_witnesses()]
    wrong = {n: (x, y) for n, a, x, y in sub if not x == y == (a,)}
    c = clean_module()
    third_bad = sum(violated(check(p, w)) != clean_violated(c, w) for w in (b, *witnesses().values(), *(w for *_, w in clause_witnesses())))
    record("4 公理獨立性與一致性", ok0 and len(good) == 18 and not wrong and third_bad == 0, 基準結構滿足全部公理=ok0, 恰違反一條之見證=f"{len(good)}/18",
           子句之見證=f"{len(sub) - len(wrong)}/{len(sub)}", 第三套實作判定不一致=third_bad, 異常={**{k: v for k, v in res.items() if k not in good}, **wrong})


# ============ 5. 隨機擾動結構之差分測試 ============
def perturb(w, rng):
    """對合格網絡隨機修改1至3處，產生多半不合格的結構。"""
    d = {a: getattr(w, a).copy() for a in w.__dataclass_fields__}
    for _ in range(rng.integers(1, 4)):
        c, N, M, m = rng.integers(13), w.N, w.M, len(d["mi"])
        i, e, x = rng.integers(N), rng.integers(M), rng.integers(m)
        if c == 0: d["g"][i] = rng.integers(14)
        elif c == 1: d["r"][i] = rng.integers(NR)
        elif c == 2: d["k"][i] = rng.integers(0, 12)
        elif c == 3: d["o"][i] = 1 - d["o"][i]
        elif c == 4: d["C"][e] = rng.integers(0, 8)
        elif c == 5: d["Q"][e] = rng.integers(0, 8)
        elif c == 6: d["s"][e] = rng.choice([x for x in range(len(TYPES)) if x != SITTER])      # 符合D-01的值域
        elif c == 12: d["t"][e] = rng.choice((NONE, *BUSINESS))
        elif c in (7, 8): d["ml"][x] = rng.integers(0, 6)
        elif c == 9:
            for a in ("mi", "me", "ml"): d[a] = np.delete(d[a], x)
        else:
            if not ((d["mi"] == d["mi"][x]) & (d["me"] == e)).any(): d["me"][x] = e
    return World(**d)


def _pert(seed):
    """以一個種子產生40個擾動結構，比對兩套公理判定、資源份額、接觸權重、接觸度與超級節點。"""
    rng = np.random.default_rng([99, seed])
    w, _ = generate(PSETS[-1 - seed // 2 % 2] if seed % 2 else p, int(rng.integers(20, 70)), seed)
    n = mism = valid = cw = sh = sm = th = 0
    seen = set()
    third = clean_module() if seed % 2 == 0 else None     # 第三套實作只適用於預設參數
    for _ in range(40):
        v = perturb(w, rng)
        G = O.from_world(v)
        a, b = check(p, v), O.axioms(p, G)
        n += 1; mism += a != b; valid += all(b.values()); seen |= set(violated(a))
        th += third is not None and clean_violated(third, v) != violated(a)
        W = derive.contacts(v).tocoo()
        Wo = O.contact_weights(G)
        d, S = O.degrees(p, G, Wo)
        df = derive.contact_degree(W.tocsr())
        cw += ({(int(x), int(y)): int(z) for x, y, z in zip(W.row, W.col, W.data)} != Wo or df.tolist() != list(d.values())
               or set(derive.super_nodes(p, df).tolist()) != S)
        if a["A-01"] and a["A-04"]:                       # D-04的適用範圍；即使違反其他公理，份額也必須一致
            sh += 1
            sm += any(abs(x - float(O.share(p, G, int(i), int(e), z))) > 1e-9 for z in range(3) for x, i, e in zip(shares(p, v, z), v.mi, v.me))
    return n, mism, valid, cw, sh, sm, th, seen


def t_perturb(pool):
    """第5項：擾動結構的差分測試。"""
    h = pool.map_async(_pert_safe, range(120), chunksize=1)
    yield
    out = [o for o in h.get() if o]
    s = [sum(o[j] for o in out) for j in range(7)]
    seen = set().union(*(o[7] for o in out))
    record("5 擾動結構差分測試", s[1] == s[3] == s[5] == s[6] == 0 and s[4] > 0 and len(seen) == 18, 結構數=s[0], 公理判定不一致=s[1], 第三套實作判定不一致=s[6], 仍滿足全部公理=s[2],
           接觸權重_接觸度_超級節點不一致=s[3], 比對份額之結構數=s[4], 份額不一致=s[5], 觸及公理數=len(seen))


def _pert_safe(s):
    """同_pert；前置條件不成立的種子略過。"""
    try:
        return _pert(s)
    except Infeasible:
        return None


# ============ 6. 生成程序差分測試（同一亂數流） ============
def fuzz_params(seed):
    """隨機產生通過V-01～V-05的非預設參數，用來尋找「合法但會出錯」的參數。"""
    rng = np.random.default_rng([7, seed])
    I = lambda a, b: int(rng.integers(a, b + 1))
    X = lambda a, b: round(float(rng.uniform(a, b)), 3)
    while True:
        lo = tuple(2 if r in (ST, TE, NU, DC, CG) else I(1, h) for r, h in enumerate(p.f_hi))
        mu = tuple(2 if r == ST else X(l, h) for r, (l, h) in enumerate(zip(lo, p.f_hi)))
        a, b = I(1, 4), I(5, 9)
        q = replace(p, q_min=(X(.01, .2), X(.3, 2), X(.3, 2)), solo_elder=X(0, 1), fw_share=X(0, 1),
                    class_size=tuple(X(2, 40) for _ in range(5)), f_lo=lo, mu=mu, sd=tuple(0 if r == ST else X(0.05, 3) for r in range(NR)),
                    team_w=(I(0, 9), I(1, 9), I(0, 9)), team_rng=((1, a), (a + 1, b), (b + 2, I(b + 2, 20))),
                    w_time=tuple(tuple(I(1, 14) for _ in x) for x in p.w_time), w_energy=tuple(tuple(I(0, 9) for _ in x) for x in p.w_energy),
                    out_p=tuple(1.0 if r in (TE, CG) else 0 if r == IN else X(0, 1) for r in range(NR)), out_child=X(0, 1),
                    bud_energy=tuple(I(0, 40) for _ in range(NR)), bud_money=tuple(I(0, 40) for _ in range(NR)),
                    ltc_p=tuple(X(0, .4) if a > 2 else 0 for a in range(14)), jail_p=tuple(X(0, .4) if a > 2 else 0 for a in range(14)), dorm_p=X(0, 1),
                    cram_p=(0, X(0, 1), X(0, 1), X(0, 1), 0), nursery_p=X(0, .5), sitter_p=X(0, .5), daycare_p=X(0, 1), unit_size=tuple(X(1, 12) for _ in range(7)),
                    alpha=tuple(X(.1, 4) for _ in range(NR)), delta=X(.01, 5), gamma=X(0, 3), venue_pc=X(.005, .1), beta=X(.1, 4),
                    staff_rate=X(0, 1), q_cap=I(20, 40), dept_guest=I(0, 5), home_shop_p=X(0, 1), studio_pc=X(0, .1), home_staff=I(1, 8))
        if not violations(q):
            return q


def extreme_params(seed):
    """隨機產生通過V-01～V-05的極端參數：每次改動1至8個參數，數值取自邊界、極大、極小與整數型別。"""
    rng = np.random.default_rng([31, seed])
    c = lambda *v: v[rng.integers(len(v))]
    w = lambda n: tuple(c(0, 0, 1, 1e-12, 1e12, 0.3) for _ in range(n))
    each = lambda n, *v: tuple(c(*v) for _ in range(n))
    while True:
        lo = tuple(2 if r in (ST, NU, DC, CG) else max(int(rng.integers(1, h + 1)), 2 if r == TE else 1) for r, h in enumerate(p.f_hi))
        q = dict(age_w=w(14), hh_w=w(c(1, 2, 3, 9, 40)), solo_elder=c(0, 1, .5), stu_p=(c(0, 1, .5), 1, 1, *each(3, 0, 1, .5), *[0] * 8),
                 class_size=each(5, 1, 1.5, 2, 7.7, 500), emp_p=(0, 0, 0, *each(11, 0, 1, .5, 1e-9)), fw_share=c(0, 1, .5), level_w=tuple(w(5) for _ in range(6)),
                 team_w=w(3), team_rng=c(p.team_rng, ((1, 1), (2, 2), (3, 3)), ((5, 5), (7, 9), (20, 60))), q_cap=c(29, 60, 100, 1000), dept_guest=c(0, 1, 500),
                 out_p=tuple(1 if r in (TE, CG) else 0 if r == IN else c(0, 1, .5) for r in range(NR)), out_child=c(0, 1, .5), alpha=each(NR, 1e-9, .1, 2, 8, 50, 900), beta=c(1e-9, .5, 2, 20, 299),
                 delta=c(1e-9, .5, 1, 2, 10 ** 6), gamma=c(0, .5, 1, 3, 10, 30, 45.0), venue_pc=c(1e-9, 1e-4, .025, .3), staff_rate=c(0, 1, .1),
                 sd=tuple(0 if r == ST else c(1e-12, 1e-3, .5, 50, 1e6) for r in range(NR)), w_rand=(1, c(1, 5), c(1, 5)), q_min=(c(.02, .4, 1e-3), c(1, .01), c(1, .01)), eps_super=c(0, 1, .01),
                 f_lo=lo, mu=tuple(2 if r == ST else float(rng.uniform(l, h)) for r, (l, h) in enumerate(zip(lo, p.f_hi))),
                 ltc_p=(0, 0, 0, *each(11, 0, .5, 1e-9)), jail_p=(0, 0, 0, *each(11, 0, .5, 1e-9)), dorm_p=c(0, 1, .5), cram_p=(0, *each(3, 0, 1, .5), 0),
                 nursery_p=c(0, .5, 1e-9), sitter_p=c(0, .5, 1e-9), daycare_p=c(0, 1, .5), unit_size=each(7, 1, 1.03, 3, 500),
                 home_shop_p=c(0, 1, .5), studio_pc=c(0, 1e-9, .008, .3, 2), home_staff=c(1, 4, 29))
        keys = {list(q)[i] for i in rng.choice(len(q), int(rng.integers(1, 9)), replace=False)}
        keys |= {"f_lo", "mu"} if keys & {"f_lo", "mu"} else set()
        z = replace(p, **{k: q[k] for k in keys})
        if not violations(z):
            return z


def _extreme(seed):
    """以一組極端參數執行兩套實作；除前置條件不成立外，任何例外都算失敗。"""
    z, N = extreme_params(seed), int(np.random.default_rng([32, seed]).choice([1, 2, 3, 7, 30, 90]))
    try:
        w, l = generate(z, N, seed)
    except Infeasible:
        return "不可行"
    except Exception as e:                                # 任何未預期的例外都是規範或程式的缺漏
        return f"例外（種子{seed}）：{e!r}"
    if not all(check(z, w).values()):
        return f"違反公理（種子{seed}）"
    G, l2 = O.gen(z, N, seed)
    H = O.from_world(w)
    return "相同" if l == l2 and all(getattr(G, x) == getattr(H, x) for x in ("g", "r", "o", "k", "typ", "biz", "C", "Q", "M")) else f"兩套輸出不同（種子{seed}）"


def t_extreme(pool):
    """第6b項：極端但合法的參數，檢驗V-01～V-05與F-1～F-4是否足以保證T-09。"""
    h = pool.map_async(_extreme, range(4000), chunksize=8)
    yield
    out = h.get()
    bad = sorted({o for o in out if o not in ("相同", "不可行")})
    record("6b 極端合法參數", not bad and out.count("相同") > 2000, 參數組數=len(out), 逐元素相同且滿足全部公理=out.count("相同"), 不可行=out.count("不可行"), 異常=len(bad), 異常例=bad[:3])


def _gd(a):
    """以同一組參數、人口與種子執行core與oracle，逐元素比對，並檢查公理與定理。"""
    N, seed, q = a
    p = PSETS[q] if q >= 0 else fuzz_params(seed)
    try:
        w, l = generate(p, N, seed)
    except Infeasible:
        w = None
    try:
        G, l2 = O.gen(p, N, seed)
    except (ValueError, AssertionError):
        G = None
    if w is None or G is None:
        return (w is None) == (G is None), True, False, True
    H = O.from_world(w)
    same = l == l2 and all(getattr(G, x) == getattr(H, x) for x in ("g", "r", "o", "k", "typ", "biz", "C", "Q", "M"))
    ax = all(O.axioms(p, H).values()) and all(check(p, w).values())
    cram = gen.g_students(p, *g_ages(p, N, seed), seed)[3]
    ax = ax and np.array_equal(fixed_count(w), np.where(w.o == 1, g_fixed_count(p, w.r, cram, seed), 1))      # T-09：外出者|F_i|恰為G-08抽得之數
    return same, ax, True, struct_theorems(w, H, p)


def t_gendiff(pool):
    """第6項：生成程序的差分測試，含預設、壓力與隨機產生的合法參數。"""
    jobs = [(N, s, 0) for N in range(1, 41) for s in range(5)] + [(N, s, 0) for N in (80, 150, 250, 400) for s in range(50)]
    jobs += [(60 + s % 90, s, -1) for s in range(400)]
    jobs += [(N, s, q) for q in (1, 2, 3, 4, 5) for N in (15, 60, 150, 250) for s in range(20)]
    assert not any(violations(x) for x in PSETS)
    h = pool.map_async(_gd, jobs, chunksize=4)
    yield
    out = h.get()
    record("6 生成程序差分測試", all(o[0] and o[1] and o[3] for o in out), 案例數=len(out), 參數組數=len(PSETS) + 400, 逐元素相同=sum(o[0] for o in out),
           可行案例=sum(o[2] for o in out), 兩者皆判不可行=sum(not o[2] for o in out),
           可行者滿足全部公理=sum(o[1] and o[2] for o in out), 可行者滿足結構定理=sum(o[3] and o[2] for o in out))


# ============ 7. 定理 ============
@theorem("T-01")
def th01(w, G, p=p):
    r"""對網絡中的每一個人，檢查標籤0恰有一個且指向家庭類；其他指向家庭類的分身點，若不是照顧與補教人員到長照或矯正機關工作，該處必為營業家庭。

    ┌─ 規範 T-01
    │ **每人恰有一個居住場所。** 在合格網絡中，每人恰有一個根分身點，且位於$`\mathcal{H}`$類。根以外
    ┊ 的分身點若指向$`\mathcal{H}`$類的場所$`e`$，則此人不住在$`e`$，而且只有兩種可能：$`e`$為長照或
    ┊ 矯正機關，此人是在該處工作的照顧與管理人員；或$`e`$為營業家庭，此人是員工、受托幼兒或顧客（
    ┊ D-16）。因此沒有營業的家庭與宿舍寢室，只有同住者的分身點。*證明。* 由A-01，每人恰有一個根分身
    ┊ 點；由A-03與表2，它指向$`\mathcal{H}`$類的場所。$`\mathcal{M}`$是集合，同一人在同一場所至多有
    ┊ 一個分身點，故指向$`e`$的分身點若不是根，此人的根必在他處。由A-04與A-07，根以外的分身點其
    ┊ $`\kappa(e)`$屬於某個$`\Theta(r,1)`$、$`\Theta(r,2)`$或$`\Omega(r)`$；由表2，home與dorm不在其
    ┊ 中，ltc與jail只出現於$`\Theta(\text{CG},1)`$。因此$`\tau(e)=\varnothing`$時，
    ┊ $`\kappa(e)=s(e)`$只能是ltc或jail，且此人為CG；$`\tau(e)\ne\varnothing`$時，由D-16，$`e`$為營
    ┊ 業家庭。$`\blacksquare`$　因此員工在他人家中的固定分身點絕不是根分身點。
    └─
    """
    return all([G.typ[e] in RESIDENCE for e, l in G.of[i].items() if l == 0] == [True] for i in G.P) and \
        all(G.biz[e] != NONE and G.typ[e] == HOME or G.r[i] == CG and l == 1 and G.typ[e] in (LTC, JAIL)
            for (i, e), l in G.M.items() if l > 0 and G.typ[e] in RESIDENCE)


@theorem("T-02")
def th02(w, G, p=p):
    r"""以精確分數加總每人三種資源的份額，須恰等於預算；並核對shares的浮點數值與精確值相差不超過1e-9。

    ┌─ 規範 T-02
    │ **每日資源守恆。** 設結構滿足D-04的適用條件。對每一個人與每一種資源，
    ┊ $`\sum_{e\in E_i}x_{d,i,e}=b_{d,r_i}`$；特別是時間份額的總和恰為1天。*證明。* 由A-01，$`E_i`$
    ┊ 至少含有根分身點；由V-04，根分身點的權重為正，其餘權重非負，故分母為正，各份額有定義，加總即得
    ┊ 預算。$`\blacksquare`$
    └─
    """
    for d in range(3):
        x = shares(p, w, d)
        for i in G.P:
            if sum(O.share(p, G, i, e, d) for e in G.of[i]) != p.budget(G.r[i], d):
                return False
        if any(abs(a - float(O.share(p, G, int(i), int(e), d))) > 1e-9 for a, i, e in zip(x, w.mi, w.me)):
            return False
    return True


@theorem("T-03")
def th03(w, G, p=p):
    r"""逐人由標籤最大者開始，一次移除一個分身點（先隨機、後固定），直到只剩根。每次移除後，其餘每一點的時間份額須嚴格增加，體力與金錢份額不得減少；這等價於加入一點時嚴格減少與不增加。

    ┌─ 規範 T-03
    │ **分身點愈多，各得時間愈少。** 增加一個分身點，不論固定或隨機，只要增加後仍符合D-04的適用條
    ┊ 件，此人原有每一個分身點的時間份額都嚴格減少；體力與金錢份額則不增加。*證明。* 分子不變，分母
    ┊ 增加的就是新分身點的權重。由V-04，時間權重皆為正，故時間份額嚴格減少；體力與金錢的權重非負，故
    ┊ 其份額不增加。$`\blacksquare`$
    └─
    """
    for i in G.P:
        more = G
        for last in sorted(G.of[i], key=G.of[i].get)[:0:-1]:       # 標籤由大到小，不含根
            less = SimpleNamespace(r=G.r, of={i: {e: l for e, l in more.of[i].items() if e != last}})
            for d in range(3):
                for e in less.of[i]:
                    a, b = O.share(p, less, i, e, d), O.share(p, more, i, e, d)
                    if a < b or d == 0 and a == b:
                        return False
            more = less
    return True


@theorem("T-04")
def th04(w, G, p=p):
    r"""比較每人固定分身點的最小時間份額與隨機分身點的最大時間份額；並核對T-05的推論：隨機分身點的各種資源均達最小耗用量。

    ┌─ 規範 T-04
    │ **固定分身點的時間不少於隨機分身點。** 對同一個人的任一固定分身點與任一隨機分身點，前者的時間
    ┊ 份額不小於後者。*證明。* 兩者的預算與分母相同，故時間份額之比為
    ┊ $`w_{0,r,\lambda}/w^{\text{R}}_0`$，由V-04知其不小於1。$`\blacksquare`$　不同的人之間則不一定
    ┊ 成立：分身點很多的人，分母較大，其固定分身點的時間份額可能少於他人的隨機分身點。
    └─
    """
    for i in G.P:
        fx = [O.share(p, G, i, e, 0) for e, l in G.of[i].items() if l <= 2]
        V = [e for e, l in G.of[i].items() if l >= 3]
        if V and min(fx) < max(O.share(p, G, i, e, 0) for e in V):
            return False
        if any(O.share(p, G, i, e, d) < Fr(str(p.q_min[d])) for e in V for d in range(3)):
            return False
    return True


@theorem("T-05")
def th05(*_):
    r"""對預設與壓力參數的全部(r,f)及k＝1至80窮舉，以精確分數判定不等式，須與k≤kmax(r,f)完全一致。

    ┌─ 規範 T-05
    │ **cut-off等價於最小資源量。** 對$`k\ge1`$與$`\ell_r\le f\le h_r`$，$`k\le k^{\max}(r,f)`$若且
    ┊ 唯若每一種資源分給各個隨機分身點的份額都不低於最小耗用量：
    │
    │ ```math
    │ \frac{b_{d,r}\,w^{\text{R}}_d}{W_d(r,f)+k\,w^{\text{R}}_d}\ge q_d,\qquad d=0,1,2.
    │ ```
    │
    │ *證明。* 分母為正，移項得$`k\,q_dw^{\text{R}}_d\le b_{d,r}w^{\text{R}}_d-q_dW_d`$；$`k`$為整
    ┊ 數，故可取下整數，再對$`d`$取最小值即得。$`\blacksquare`$　由於$`v_i\le k_i\le k^{\max}`$，合
    ┊ 格網絡中每一個隨機分身點實際分得的時間都不少於$`q_0`$，預設為一天的2%。
    └─
    """
    for q in PSETS:
        for r in range(NR):
            for f in range(q.f_lo[r], q.f_hi[r] + 1):
                m = kmax(q, r, f)
                for k in range(1, 81):
                    ok = all(Fr(q.budget(r, d) * q.w_rand[d], sum(q.weights(r, d)[:f]) + k * q.w_rand[d]) >= Fr(str(q.q_min[d]))
                             for d in range(3))
                    if ok != (k <= m):
                        return False
    return True


@theorem("T-06")
def th06(*_):
    r"""對預設與壓力參數的每個角色與每一個相鄰的f，檢查截斷值不增加。

    ┌─ 規範 T-06
    │ **固定分身點擠壓隨機分身點。** 對$`\ell_r\le f<h_r`$，$`k^{\max}(r,f+1)\le k^{\max}(r,f)`$。*
    ┊ 證明。* 由V-04，各權重非負，故$`W_d(r,f)`$對$`f`$非遞減，而下整數、最小值及與0取最大值都保持單
    ┊ 調性。$`\blacksquare`$
    └─
    """
    return all(kmax(q, r, f + 1) <= kmax(q, r, f) for q in PSETS for r in range(NR) for f in range(q.f_lo[r], q.f_hi[r]))


@theorem("T-07")
def th07(w, G, p=p):
    r"""以三種方式計算熟識關係：稀疏矩陣投影、各場所固定成員的完全圖聯集、D-07的定義；三者須相同。

    ┌─ 規範 T-07
    │ **熟識圖是完全圖的聯集。** $`\mathcal{K}=\bigcup_{e\in E}\binom{F^e}{2}`$，因此每一個場所的固
    ┊ 定成員都構成完全圖，包括家庭、寢室、班級、照顧單元與部門的成員，以及開放場所的員工；營業家庭的
    ┊ 固定成員包含同住者與員工，或同住者與受托幼兒，但不含顧客。*證明。* 
    ┊ $`F_i\cap F_j\ne\varnothing`$等價於存在$`e`$使$`i,j\in F^e`$。$`\blacksquare`$　$`F^e`$只計當
    ┊ 天到場者，因此未外出的同事與同學不在其中。熟識不具遞移性：甲與乙為家人，乙與丙為同事，甲與丙未
    ┊ 必熟識。因此$`\mathcal{K}`$不是等價關係，不能以分群代替。
    └─
    """
    A = derive.acquaintance(w).tocoo()
    U = {c for e in G.E for c in combinations(sorted(O.FE(G, e)), 2)}
    return {(int(i), int(j)) for i, j in zip(A.row, A.col)} == U == \
        {(i, j) for i, j in combinations(G.P, 2) if O.acquainted(G, i, j)}


@theorem("T-08")
def th08(w, G, p=p):
    r"""熟識矩陣的每一個非零元素，在接觸矩陣中也必須非零。

    ┌─ 規範 T-08
    │ **熟識者必有接觸。** $`\mathcal{K}\subseteq\mathcal{C}`$，故緊密接觸就是全部熟識關係，
    ┊ $`\mathcal{C}\cap\mathcal{K}=\mathcal{K}`$。*證明。* $`F_i\cap F_j\subseteq E_i\cap E_j`$。
    ┊ $`\blacksquare`$
    └─
    """
    A, W = derive.acquaintance(w), derive.contacts(w)
    return A.nnz == A.multiply(W > 0).nnz


@theorem("T-09")
def th09(*_):
    r"""以預設參數的3,000人與10,000人，以及預設與壓力參數的400人實例，判定全部公理，並逐人核對固定分身點數：外出者恰為G-08所得的f*，未外出者恰為1。更多小規模的案例見第6項。

    ┌─ 規範 T-09
    │ **生成程序終止且健全。** 在V-01至V-05及F-1至F-4之下，$`\mathcal{G}`$以機率1終止，且輸出滿足
    ┊ A-01至A-18，外出者的固定分身點數恰為G-08所得的$`f^\ast_i`$，未外出者恰為1。*證明。* 角色方面，
    ┊ 每人依G-01分為機構住民與其他人，後者依G-04分為就學與未就學，未就學者依G-05分為就業與未就業，就
    ┊ 業者依G-06、G-13與G-07分為TE、CG、OW、FW與WK，未就業者依年齡組、家庭規模與白天去處分為CH、NU、
    ┊ HM、SE、EL與DC；各次劃分皆互斥且窮盡，因此每人恰有一個角色，$`r`$是$`P`$上的全函數。固定分身點
    ┊ 方面，CH、HM、EL、SE、IN與OW因$`\Theta(r,1)=\varnothing`$而有$`h_r=1`$（V-03），故
    ┊ $`f^\ast_i=1`$，只有根分身點；ST、TE、NU、DC與CG由G-06必得一個班級或單元，其中送居家托育的NU由
    ┊ G-13得到一戶保母家，且選保母時已略過家中有這類幼兒的人，故該處不是他自己的家；V-03保證其
    ┊ $`f^\ast_i\ge2`$；NU、DC與CG因$`\Theta(r,2)=\varnothing`$而有$`h_r=2`$，故恰為2；學生的
    ┊ $`f^\ast_i=2+x_i`$，$`x_i=1`$者由G-06恰得一個安親補習班；$`f^\ast_i=3`$的TE以班級為標籤1，再由
    ┊ G-09得到一個部門職位為標籤2；WK與FW的$`f^\ast_i-1`$個職位也由G-09逐一指派，且各在不同的場所；
    ┊ 未外出者由G-10去除標籤1與2的分身點，標籤連續性與各場所的名額限制不受影響。終止性方面，家庭規模
    ┊ 與部門規模都至少為1，因此家庭的迴圈次數有限，部門的兩個不等式也必定在有限次之後成立；另需
    ┊ $`K_{\text{W}}`$個職位不超過$`\bar Q_{\text{H}}`$的部門，由V-05，每次抽得這種部門的機率不小於
    ┊ $`10^{-3}`$，故以機率1在有限次之後達成，$`K_{\text{W}}=0`$時則必終止。職位方面，經營者占去
    ┊ $`K_{\text{S}}+K_{\text{W}}`$個職位之後，指派任一職位之前，其他人至多已用去
    ┊ $`D-K_{\text{S}}-K_{\text{W}}-1`$個，剩餘名額至少$`\bar Q+\bar Q_{\text{H}}+1`$個；此人已連結
    ┊ 的場所至多兩個，其一是第一個職場，剩餘名額少於$`\bar Q`$，其二是自己家中的營業場所，剩餘名額少
    ┊ 於$`\bar Q_{\text{H}}`$，所以排除之後必定還有名額，教師限於部門時亦同。排除的方法是把權重設為
    ┊ 0，而Inv只會選出權重為正的索引：若$`w_j=0`$，累積和在$`j`$並未增加，$`j`$就不可能是累積和首次
    ┊ 大於$`u\sum_xw_x`$的索引；因捨入而取最後一個索引時，其權重依D-10也是正的。因此被排除的場所絕不
    ┊ 會被選出。營業家庭方面，$`K_{\text{S}}`$與$`K_{\text{W}}`$的定義保證經營者與可移入的場所都足
    ┊ 夠，F-4保證保母足夠；候選者的家庭互異，因此每個營業家庭恰有一名經營者，A-18成立。A-01與A-03由
    ┊ G-01至G-04及G-06成立：機構住民的根為ltc或jail，住宿生的根為dorm，其餘的人的根為home。A-11方
    ┊ 面，沒有營業的家庭由G-02與G-03恰好住滿，寢室與舍房的名額等於編入的人數加負責人數；根分身點不因
    ┊ 未外出而消失，負責人又必定到場（$`\pi_{\text{CG}}=1`$），故都恰好住滿；家庭規模至少為1，寢室與
    ┊ 舍房也至少編入一名住民（G-06），故$`m_e\ge1`$。A-12由G-03第一、二步成立。A-02、A-04、A-05、
    ┊ A-06由表2與G-04、G-06、G-08、G-09、G-13成立，其中員工與受托幼兒所到的營業家庭，其對外型別由
    ┊ G-13決定；A-07、A-08由G-12的$`\Lambda`$與標籤規則成立；A-09、A-10由名額扣減與$`Q_e`$的定義成
    ┊ 立，營業家庭的名額為同住人數加上經營者以外的職位數或受托幼兒數；A-13由G-06與
    ┊ $`\pi_{\text{TE}}=\pi_{\text{CG}}=1`$成立；A-14由V-03與G-01至G-07、G-13成立，其中V-03使大專學
    ┊ 生的年齡組不小於3，且$`p^{\text{cram}}_{\text{U}}=0`$使其$`x_i=0`$，故住宿生都在15歲以上，也沒
    ┊ 有標籤2；A-15由G-11的上界成立；A-17方面，外出者由$`m_1\ge1`$得$`z_i\ge1`$（V-04保證
    ┊ $`m_2\ge m_1`$），未外出者$`z_i=0`$；V-03的$`\pi_{\text{IN}}=0`$與
    ┊ $`\pi_{\text{TE}}=\pi_{\text{CG}}=1`$使機構住民不外出，負責人必定外出。A-16方面，指派隨機分身
    ┊ 點之前，$`n_e=n^{\text{F}}_e\le Q_e\le C_e`$；其後每次使$`n_e`$加1之前，均已確認$`n_e<C_e`$。
    ┊ $`\blacksquare`$
    └─
    """
    done = 0
    for q, N, s in [(p, 3000, 1), (p, 10000, 2), *((q, 400, s) for q in PSETS for s in range(3))]:
        try:
            w, _ = generate(q, N, s)
        except Infeasible:
            continue
        done += 1
        cram = g_students(q, *g_ages(q, N, s), s)[3]
        if not all(check(q, w).values()) or (fixed_count(w) != np.where(w.o == 1, g_fixed_count(q, w.r, cram, s), 1)).any():
            return False
    return done >= 10


@theorem("T-10")
def th10(*_):
    r"""直接由D-13的機率計算以人加權的級距占比，須等於官方占比。

    ┌─ 規範 T-10
    │ **規模偏誤可精確反轉。** 依D-13產生部門時，以人加權的級距占比恰等於官方占比：
    ┊ $`\mathbb{E}[X\,;X\in I_c]/\mathbb{E}[X]=q^{\text{team}}_c/\sum_{c'}q^{\text{team}}_{c'}`$。*
    ┊ 證明。* $`\sum_{x\in I_c}x\cdot q^{\text{team}}_c/(\bar m_c|I_c|)=q^{\text{team}}_c`$，因為
    ┊ $`\sum_{x\in I_c}x=\bar m_c|I_c|`$。$`\blacksquare`$　此結論針對D-13的分布；G-09累計至名額充足
    ┊ 即停止，最後一個部門會略微偏大，小型部門至少$`K_{\text{W}}`$個的要求也可能使小型部門偏多，兩者
    ┊ 的影響都隨部門數增加而減少。　由此得到的平均部門規模為5.69人；工業及服務業普查的從業員工
    ┊ 9,605,372人除以場所單位1,549,583家（Taipei City Department of Budget, Accounting and 
    ┊ Statistics [Taipei DBAS], 2023）則為6.20人。兩者資料來源不同而數值相近。
    └─
    """
    f, x = team_pmf(p), np.arange(1, p.team_rng[-1][1] + 1)
    share = np.array([(f * x)[lo - 1:hi].sum() for lo, hi in p.team_rng]) / (f * x).sum()
    return np.allclose(share, np.array(p.team_w) / sum(p.team_w), atol=1e-12)


@theorem("T-11")
def th11(*_):
    r"""對兩種下界、5種上界與181個指數值，檢查平均數嚴格遞減，且在指數為正時落在開區間之內；以數值微分核對導數＝-Cov(Z,ln Z)；並檢查各角色依f加權的平均數也嚴格遞減。

    ┌─ 規範 T-11
    │ **平均數與冪次指數一一對應。** 設$`Z\sim\text{PL}(\alpha;m_1,m_2)`$且$`m_1<m_2`$，則
    ┊ $`\mathbb{E}[Z]`$是$`\alpha`$的嚴格遞減函數。*證明。* 直接微分得
    ┊ $`\frac{d}{d\alpha}\mathbb{E}[Z]=-\text{Cov}(Z,\ln Z)`$，而$`Z`$與$`\ln Z`$同為嚴格遞增且不為
    ┊ 常數，故共變異數為正。$`\blacksquare`$　因此給定cut-off與固定分身點數$`f`$之後，「指定平均造訪
    ┊ 場所數」與「指定冪次指數」等價；在$`\alpha>0`$的範圍內，可達到的平均數限於開區間
    ┊ $`(m_1,\tfrac{m_1+m_2}{2})`$。同一角色若有多種$`f`$，$`m_1`$與$`m_2`$隨之不同，角色的平均數則
    ┊ 是各$`f`$的加權平均，其權重與$`\alpha`$無關；只要至少一種$`f`$滿足$`m_1<m_2`$，它仍是
    ┊ $`\alpha`$的嚴格遞減函數，所以「依角色指定」時一一對應依然成立，只是可達到的範圍不再是上述的單
    ┊ 一區間。
    └─
    """
    g = np.linspace(-3, 6, 181)
    for lo, m in product((1, 2), (3, 4, 7, 14, 36)):
        x = np.arange(lo, m + 1)
        mean = lambda a: (pl_pmf(a, lo, m) * x).sum()
        v = np.array([mean(a) for a in g])
        if not (np.diff(v) < 0).all() or not ((lo < v) & (v < (lo + m) / 2))[g > 1e-9].all():
            return False
        for a in (0.5, 1.5, 2.5):
            q = pl_pmf(a, lo, m)
            cov = (q * x * np.log(x)).sum() - (q * x).sum() * (q * np.log(x)).sum()
            if abs((mean(a + 1e-5) - mean(a - 1e-5)) / 2e-5 + cov) > 1e-6:
                return False
    for a in (TE, WK, FW):                                          # 角色的平均數：各f的加權平均，權重為D-12的機率
        fs = range(p.f_lo[a], p.f_hi[a] + 1)
        rng = [(max(1, f - 1), f - 1 + kmax(p, a, f)) for f in fs]
        v = np.array([sum(c * (pl_pmf(x, lo, hi) * np.arange(lo, hi + 1)).sum()
                          for c, (lo, hi) in zip(dtn_pmf(p.mu[a], p.sd[a], p.f_lo[a], p.f_hi[a]), rng)) for x in g])
        if not (np.diff(v) < 0).all():
            return False
    return True


@theorem("T-12")
def th12(*_):
    r"""以兩個等權的混合為例，其峰度都不等於常態分布的3：一例的標準差皆為正，一例含有標準差為0的角色；並核對預設參數中標準差為正的角色只有TE與WK。例子只是數值例證，一般情形由條文的證明負責。

    ┌─ 規範 T-12
    │ **角色混合破壞整體常態性。** 若占比為正的角色之中，至少有兩個角色的$`(\mu_r,\sigma_r)`$不同，
    ┊ 則其混合分布不是常態分布。*證明。* 若這些角色的$`\sigma_r`$皆為正，有限個常態分布的混合具有可
    ┊ 辨識性（Teicher, 1963）；若混合等於單一常態，則同一分布有兩種不同的混合表示，矛盾。若其中有角
    ┊ 色的$`\sigma_r=0`$，則混合在$`\mu_r`$這一點有正的機率，因此不是標準差為正的常態分布；又因另有
    ┊ 角色的$`(\mu_r,\sigma_r)`$不同，混合不會集中於單一數值，因此也不是退化的常態分布。
    ┊ $`\blacksquare`$　在預設參數下，只有教師與一般上班族的$`\sigma_r`$為正，其餘11個角色皆為0，屬
    ┊ 於後一種情形。D-12是有界的離散分布，此處所論為其截斷與離散化之前的常態分布。因此檢驗常態性必須
    ┊ 在角色內進行，不可對全人口進行。
    └─
    """
    pi, mu = np.array([.5, .5]), np.array([1., 2.])
    for s in (np.array([.35, .35]), np.array([0., .35])):
        m = pi @ mu
        v = pi @ ((mu - m) ** 2 + s ** 2)
        k4 = pi @ ((mu - m) ** 4 + 6 * (mu - m) ** 2 * s ** 2 + 3 * s ** 4)
        if abs(k4 / v ** 2 - 3) <= 0.1:
            return False
    return [r for r in range(NR) if p.sd[r] > 0] == [TE, WK]


@theorem("T-13")
def th13(w, G, p=p):
    r"""在實際網絡上核對兩個恆等式與接觸度上界。

    ┌─ 規範 T-13
    │ **計數恆等式與接觸度上界。**
    │
    │ ```math
    │ \sum_i|E_i|=\sum_en_e=|\mathcal{M}|,\qquad\sum_{i<j}W_{ij}=\sum_e\binom{n_e}{2},\qquad 
    ┊ d_i\le\sum_{e\in E_i}(C_e-1).
    │ ```
    │
    │ *證明。* 第一式分別由人與場所兩側計算邊數；第二式是對同一場所的人對做重複計數；第三式中，第
    ┊ $`i`$人在場所$`e`$至多遇見$`n_e-1`$人，由A-16知其不大於$`C_e-1`$，再對場所取聯集上界。
    ┊ $`\blacksquare`$　第三式說明接觸人數的分布同樣具有物理性的cut-off。
    └─
    """
    n, W = place_count(w), derive.contacts(w)
    d = derive.contact_degree(W)
    up = np.zeros(w.N, int)
    np.add.at(up, w.mi, w.C[w.me] - 1)
    return sum(len(x) for x in G.of.values()) == sum(len(x) for x in G.at.values()) == len(w.mi) == n.sum() \
        and int(W.sum()) == int((n * (n - 1) // 2).sum()) and (d <= up).all()


@theorem("T-14")
def th14(*_):
    r"""對20個網絡檢查編碼、解碼、再編碼皆不變，並經parquet與csv往返；另以14種不合格的資料表確認decode全部拒絕。

    ┌─ 規範 T-14
    │ **結構與資料表互換。** D-14的編碼$`\Phi`$是雙射，由符合D-01值域、且各項數值都能以64位元帶號整
    ┊ 數表示的結構，對應到符合D-14五個條件的資料表，$`\Phi^{-1}\circ\Phi=\text{id}`$且
    ┊ $`\Phi\circ\Phi^{-1}=\text{id}`$。*證明。* 三張表的主鍵分別為$`i`$、$`e`$與$`(i,e)`$，各欄正是
    ┊ D-01中函數的值；函數由其圖形唯一決定，而正規排序消除了列序造成的多重表示。$`\blacksquare`$
    └─
    """
    import pandas as pd
    for s in range(20):
        w, _ = generate(p, 300 + 10 * s, s)
        t = encode(w)
        if decode(t) != w:
            return False
        u = encode(decode(t))
        if any(not t[k].equals(u[k]) for k in t):
            return False
        v = {}
        for k in t:
            b = io.BytesIO(); t[k].to_parquet(b); b.seek(0)
            c = io.StringIO(t[k].to_csv(index=False))
            v[k] = pd.read_parquet(b)
            if not pd.read_csv(c).equals(t[k]):
                return False
        if decode(v) != w:
            return False
    bad = 0
    for f in (lambda t: t.update(mirrors=pd.concat([t["mirrors"], t["mirrors"].iloc[:1]])),
              lambda t: t.update(mirrors=t["mirrors"].assign(eid=t["mirrors"]["eid"] + 10 ** 6)),
              lambda t: t.update(mirrors=t["mirrors"].assign(label=-1)),
              lambda t: t.update(persons=t["persons"].assign(pid=t["persons"]["pid"] + 1)),
              lambda t: t.update(mirrors=t["mirrors"].iloc[::-1]),
              lambda t: t.update(mirrors=t["mirrors"].assign(label=t["mirrors"]["label"] + 0.7)),
              lambda t: t.update(persons=t["persons"].astype({"k_random": "uint64"})),
              lambda t: t.update(places=t["places"].astype("int32")),
              lambda t: t.update(places=t["places"].assign(note=1)),
              lambda t: t.update(persons=t["persons"].assign(role=99)),
              lambda t: t.update(persons=t["persons"].assign(k_random=-3)),
              lambda t: t.update(places=t["places"].assign(type=77)),
              lambda t: t.update(places=t["places"].assign(type=SITTER)),
              lambda t: t.update(places=t["places"].assign(business=HOME))):
        q = encode(w)
        f(q)
        try:
            decode(q)
        except ValueError:
            bad += 1
    return bad == 14


@theorem("T-15")
def th15(w, G, p=p):
    r"""逐人檢查：未外出者只有根分身點，接觸度等於該處人數減1，且該處沒有營業時，在場者都是固定成員；外出者至少預定造訪一處。

    ┌─ 規範 T-15
    │ **未外出者的接觸限於居住場所。** 在合格網絡中，若$`o_i=0`$，則$`E_i`$只含其根分身點所在的場所
    ┊ $`e`$，且$`d_i=n_e-1`$；$`\tau(e)=\varnothing`$時，接觸者都是該處的固定成員，亦即同住的家人或
    ┊ 室友，或照顧與管理人員；$`e`$為營業家庭時，接觸者還包括當天的員工、受托幼兒與顧客（D-16）。若
    ┊ $`o_i=1`$，則其預定造訪場所數至少為1。*證明。* 由A-17與$`f_i\ge1`$，未外出者$`f_i=1`$且
    ┊ $`k_i=0`$；由A-08，$`V_i=\varnothing`$，故$`E_i`$只含根分身點所在的$`e`$，接觸者就是當天連結
    ┊ $`e`$的其他人。這些人的組成由T-01得知。外出者的部分即為A-17。$`\blacksquare`$　因此在家開店的
    ┊ 人與其家人，即使整天沒有出門，仍可能接觸許多顧客。
    └─
    """
    d = derive.contact_degree(derive.contacts(w))
    for i in G.P:
        root = next(e for e, l in G.of[i].items() if l == 0)
        if G.o[i] == 0 and (set(G.of[i]) != {root} or d[i] != len(G.at[root]) - 1):
            return False
        if G.o[i] == 0 and G.biz[root] == NONE and set(G.at[root]) != set(O.FE(G, root)):
            return False
        if G.o[i] == 1 and O.visits(G, i) < 1:
            return False
    return True


@theorem("T-16")
def th16(w, G, p=p):
    r"""緊急狀態下每人恰有一個分身點，接觸圖恰為各居住場所的完全圖，且接觸者皆為熟識。

    ┌─ 規範 T-16
    │ **緊急狀態只剩同住者。** 設$`\mathbb{G}`$為合格網絡。在$`\mathbb{G}^{\text{E}}`$中，每人恰有一
    ┊ 個分身點，接觸圖是各居住場所成員之完全圖的不相交聯集，且
    ┊ $`\mathcal{C}^{\text{E}}\subseteq\mathcal{K}`$。*證明。* 由A-01，每人恰保留一個分身點，因此任
    ┊ 兩個居住場所的成員不相交，同一場所的成員兩兩接觸；根分身點屬於固定分身點，故接觸者皆為熟識。
    ┊ $`\blacksquare`$　因此緊急狀態下的接觸度就是同住人數減1，營業家庭也不例外，因為營業別雖然保
    ┊ 留，員工與顧客都已不在；這是社會分身點模型中隔離措施的極限。
    └─
    """
    lock = derive.lockdown(w)
    H = O.from_world(lock)
    A, K = derive.contacts(lock).tocoo(), derive.acquaintance(w)
    pairs = {(int(i), int(j)) for i, j in zip(A.row, A.col)}
    rooms = [sorted(H.at[e]) for e in H.E if H.at[e]]
    if any(len(H.of[i]) != 1 for i in H.P) or sorted(i for room in rooms for i in room) != list(H.P):
        return False
    if pairs != {c for room in rooms for c in combinations(room, 2)} or any(K[i, j] == 0 for i, j in pairs):
        return False
    return True


@theorem("T-17")
def th17(*_):
    r"""對預設與壓力參數各生成數個網絡，重新執行G-09取得開放場所與部門原來的型別、容量與職位數，與網絡中的對外型別、對外容量與對外職位數逐一比對。

    ┌─ 規範 T-17
    │ **移入家庭不改變對外供給。** 設G-09產生的開放場所共$`\lceil\nu N\rceil`$個。在$`\mathcal{G}`$
    ┊ 的輸出中，$`\kappa(e)\in\mathcal{O}`$的場所仍恰有$`\lceil\nu N\rceil`$個，其型別
    ┊ $`\kappa(e)`$、對外容量$`C^{\text{B}}_e`$與職位數恰為G-09所抽得者，其中營業家庭的職位數為名額
    ┊ 扣除經營者以外的同住者，即$`Q_e-(m_e-1)`$；$`\kappa(e)=\text{dept}`$的場所亦同。*證明。* 沒有
    ┊ 移入家庭者，$`\tau(e)=\varnothing`$，三者不變。移入規模為$`X_h`$的家庭者，由G-13，營業別即原來
    ┊ 的型別，且$`C_e=X_h+c-1`$、$`Q_e=X_h+c'-1`$，其中$`c`$與$`c'`$為原來的容量與職位數；根分身點恰
    ┊ 有$`X_h`$個，故$`m_e=X_h`$，由D-16得$`C^{\text{B}}_e=c`$，職位數同理為$`c'`$。每個場所至多移入
    ┊ 一個家庭，每個家庭至多接受一個場所，因此總數不變。$`\blacksquare`$　這表示家庭商店是由普查的商
    ┊ 家總數中劃出，而不是另外增加；全體開放場所的對外容量也仍服從單一冪次律。
    └─
    """
    for q in PSETS:
        for s in range(6):
            try:
                w, _ = generate(q, 400, s)
            except Infeasible:
                continue
            vs, vC, vQ = g_venues(q, 400, s)
            f = g_fixed_count(q, w.r, g_students(q, *g_ages(q, 400, s), s)[3], s)
            home = w.t != NONE
            team = g_departments(q, w.r, f, vQ, int((home & (w.t >= OPEN[0])).sum()), int((w.t == DEPT).sum()), s)
            kap, C = public_type(w), public_capacity(w)
            Q = w.Q - np.where(home, resident_count(w) - 1, 0)      # 〈$Q_e-(m_e-1)$〉
            got = sorted((int(a), int(b), int(c)) for a, b, c in zip(kap, C, Q) if a in OPEN or a == DEPT)
            if got != sorted([*zip(vs.tolist(), vC.tolist(), vQ.tolist()), *((DEPT, int(x) + q.dept_guest, int(x)) for x in team)]):
                return False
    return True


def t_theorems():
    """第7項：逐條執行定理的檢驗函式。"""
    w, _ = generate(p, 400, 5)
    G = O.from_world(w)
    res = {k: bool(f(w, G)) for k, f in sorted(THEOREMS.items())}
    record("7 定理T-01～T-17", all(res.values()) and len(res) == 17, 通過=f"{sum(res.values())}/17", 未通過=[k for k, v in res.items() if not v],
           截斷等價性窮舉數=80 * sum(h - l + 1 for q in PSETS for l, h in zip(q.f_lo, q.f_hi)))


def t_theorem_faults():
    """第7b項：刻意造成6種錯誤，確認對應的定理檢驗能發現；每次測試後立即復原。"""
    w, _ = generate(p, 400, 5)
    G = O.from_world(w)
    here = globals()                                      # 子行程中，函式的全域變數與模組物件的屬性是兩份，因此須改寫前者
    found = {}

    def fault(name, thm, space, attr, change):
        """暫時以change改寫命名空間space中的attr，再執行定理thm的檢驗；檢驗不成立即為發現。"""
        old = space[attr]
        space[attr] = change(old)
        try:
            found[name] = not THEOREMS[thm](w, G)
        finally:
            space[attr] = old

    def quota(f):
        def g(*a, **k):
            x, lost = f(*a, **k)
            return World(x.g, x.r, x.o, x.k, x.s, x.t, x.C, x.Q + (x.t >= OPEN[0]), x.mi, x.me, x.ml), lost
        return g
    fault("T-03 體力份額隨分身點增加", "T-03", vars(O), "share", lambda f: lambda p, g, i, e, d: f(p, g, i, e, d) * (len(g.of[i]) ** 3 if d == 1 else 1))
    fault("T-06 壓力參數的cut-off隨固定分身點增加", "T-06", here, "kmax", lambda f: lambda q, r, x: f(q, r, x) + (0 if q is p else 100 * x))
    fault("T-09 漏掉第二個職位", "T-09", vars(gen), "g_posts", lambda f: lambda *a: [x for x in f(*a) if x[2] != 2])
    fault("T-11 下界為2時指數反號", "T-11", here, "pl_pmf", lambda f: lambda a, lo, hi: f(-a if lo == 2 else a, lo, hi))
    fault("T-17 家庭商店的名額多1", "T-17", here, "generate", quota)
    # T-15：一名外出者以隨機分身點進入未外出者所住的一般家庭
    root = {int(i): int(e) for i, e, l in zip(w.mi, w.me, w.ml) if l == 0}
    e = next(root[i] for i in range(w.N) if w.o[i] == 0 and w.t[root[i]] == NONE)
    v = next(j for j in range(w.N) if w.o[j] == 1 and root[j] != e and e not in G.of[j] and max(G.of[j].values()) < 3)
    x = _world(w.g, w.r, w.o, w.k, w.s, w.t, w.C, w.Q, [*zip(w.mi.tolist(), w.me.tolist(), w.ml.tolist()), (v, e, 3)])
    found["T-15 一般家庭混入訪客"] = not THEOREMS["T-15"](x, O.from_world(x))
    record("7b 定理檢驗的有效性", len(found) == 6 and all(found.values()), 刻意錯誤被發現=f"{sum(found.values())}/{len(found)}", 未發現=[k for k, v in found.items() if not v])


# ============ 8. 分布符合度 ============
def pvals(a):
    """生成一個網絡並計算各項適合度p值。"""
    N, seed = a
    return p_values(p, generate(p, N, seed)[0], seed)


def t_gof(pool):
    """第8項：大樣本的適合度檢定，以及多次重複後p值是否均勻。"""
    h1 = pool.map_async(pvals, [(20000, 1000 + s) for s in range(8)], chunksize=1)
    h2 = pool.map_async(pvals, [(4000, s) for s in range(120)], chunksize=2)
    yield
    big, many = h1.get(), h2.get()
    names = list(big[0])
    allp = [x[k] for x in big for k in names if not np.isnan(x[k])]
    # 部門規模因「累計至名額充足為止」的停止規則，單次實例帶有極小的停止偏差，故同時檢視p值之均勻性
    col = {k: [x[k] for x in many if not np.isnan(x[k])] for k in names}
    ks = {k: stats.kstest(v, "uniform").pvalue for k, v in col.items() if len(v) >= 100}
    skipped = [k for k in names if k not in ks]           # 期望次數不足者只以大樣本檢定，並明列
    assert all(np.isfinite(v) for v in ks.values()) and all(any(not np.isnan(x[k]) for x in big) for k in names)
    thr1, thr2 = 0.01 / len(allp), 0.01 / len(ks)
    record("8 分布符合度", min(allp) > thr1 and min(ks.values()) > thr2, 檢定數=len(allp), 最小p值=float(f"{min(allp):.4g}"),
           Bonferroni門檻=float(f"{thr1:.3g}"), p值均勻性之最小KS_p=float(f"{min(ks.values()):.4g}"), KS門檻=float(f"{thr2:.3g}"),
           僅以大樣本檢定=skipped, 各項KS={k: round(float(v), 3) for k, v in ks.items()})


# ============ 9. 參數回復 ============
def t_recover():
    """第9項：由生成資料估計參數，與設定值相差須在3.29個標準誤之內。"""
    tr = []
    w, _ = generate(p, 20000, 321, trace=tr)
    est = estimate(p, w, tr)
    zs = {k: (a - t) / s for k, (a, s, t) in est.items()}
    record("9 參數回復", len(est) == 5 and all(abs(z) < 3.29 for z in zs.values()),
           估計={k: f"{a:.4f}±{s:.4f}（真值{t}，z={zs[k]:+.2f}）" for k, (a, s, t) in est.items()})


# ============ 10. 偏好依附之精確機率 ============
def tiny():
    """供第10項使用的極小網絡：第0至2人各住一戶、各造訪一處；第6場所為3人同住的家庭商店，對外容量為2，經營者已計入。"""
    s = [HOME] * 3 + [REST] * 3 + [HOME]
    return _world([5] * 6, [HM] * 3 + [OW, HM, HM], [1] * 3 + [0] * 3, [1] * 3 + [0] * 3, s, [NONE] * 6 + [SHOP], [1, 1, 1, 2, 1, 3, 4], [1] * 6 + [3],
                  [(i, i, 0) for i in range(3)] + [(i, 6, 0) for i in (3, 4, 5)])


def _tiny(a):
    """對極小網絡重複執行G-12，統計各種結果的次數。"""
    w, c = tiny(), {}
    for s in range(*a):
        new, _ = g_attach(p, w, s)
        k = tuple(e for _, e, _ in sorted(new))
        c[k] = c.get(k, 0) + 1
    return c


def t_exact(pool):
    """第10項：以窮舉算出G-12各種結果的精確機率，與大量模擬的次數比較。"""
    h = pool.map_async(_tiny, [(x, x + 2500) for x in range(0, 60000, 2500)], chunksize=1)
    yield
    cap, ex = {3: 2, 4: 1, 5: 3, 6: 2}, {}                # 對外容量；第6場所的對外人數自1起算
    def rec(order, n, got, pr):
        if len(got) == 3:
            k = tuple(got[i] for i in range(3))
            ex[k] = ex.get(k, 0) + pr / 6
            return
        ok = [e for e in cap if n[e] < cap[e]]
        tot = sum(n[e] + 1 for e in ok)
        for e in ok:
            rec(order, {**n, e: n[e] + 1}, {**got, order[len(got)]: e}, pr * Fr(n[e] + 1, tot))
    for o in permutations(range(3)):
        rec(o, {3: 0, 4: 0, 5: 0, 6: 1}, {}, Fr(1))
    T, cs = 60000, h.get()
    ob = {k: sum(c.get(k, 0) for c in cs) for k in ex}
    pv = stats.chisquare([ob[k] for k in ex], [float(ex[k]) * T for k in ex]).pvalue
    record("10 偏好依附精確機率", sum(ex.values()) == 1 and sum(ob.values()) == T and pv > 0.001, 結果種類=len(ex),
           精確機率總和=str(sum(ex.values())), 模擬次數=T, 卡方p值=round(float(pv), 4))


# ============ 11. 程式突變測試 ============
MUT = [("generator", "n[E] < w.C[E]", "n[E] <= w.C[E]", "容量上限差一"),
       ("generator", "ok[where[a][e]] = False", "pass", "允許重複場所"),
       ("generator", "(m[E] + float(p.delta))", "(m[E] + 2 * float(p.delta))", "初始吸引力錯誤"),
       ("generator", "enumerate(np.argsort(u[0], kind=\"stable\"))", "enumerate(range(len(i_)))", "不依隨機次序指派"),
       ("generator", "        m[e] += 1\n", "        pass\n", "人數未更新（失去富者益富）"),
       ("generator", "n, m = place_count(w), public_count(w)", "n, m = 0 * place_count(w), 0 * place_count(w)", "未計入固定成員"),
       ("generator", "2 + int(j_[v])", "3 + int(j_[v])", "隨機標籤錯位"),
       ("generator", "left[e] -= 1", "left[e] -= 0", "名額未扣除"),
       ("generator", "w[first[i]] = 0", "pass", "兼職可重複同一職場"),
       ("generator", "heads = by(1,", "heads = by(0,", "重用亂數造成戶長年齡偏誤"),
       ("generator", "size[m] -= c[m] - n", "pass", "末戶未截尾"),
       ("generator", "k[x] = lo + inv(", "k[x] = 1 + lo + inv(", "冪次律起點錯誤"),
       ("generator", "if o[i]]", "]", "未外出者仍連結職場"),
       ("generator", "u[x]) - (b - 1)", "u[x])", "造訪數未扣除固定去處"),
       ("generator", "w / ((lo + hi) / 2) / (hi - lo + 1)", "w / (hi - lo + 1)", "未反轉規模偏誤"),
       ("generator", "np.arange(len(x)) % m ", "np.minimum(np.arange(len(x)) // math.ceil(c), m - 1) ", "班級未均分"),
       ("generator", "max(1, math.ceil(dec(p.staff_rate)", "max(0, math.floor(dec(p.staff_rate)", "員工名額取整錯誤"),
       ("structure", "np.bincount(w.mi, wt, minlength=w.N)", "np.bincount(w.mi, np.where(w.ml <= 2, wt, 0), minlength=w.N)", "份額分母漏計隨機分身點"),
       ("structure", "min(best, v)", "max(best, v)", "資源截斷取最大值"),
       ("structure", "(b * wr - q * W)", "(b * wr - W)", "最小耗用量未乘入固定權重"),
       ("structure", "sum(p.weights(r, d)[:f])", "p.weights(r, d)[0]", "固定分身點未瓜分資源"),
       ("relations", "_project(w, w.ml <= 2)", "_project(w, w.ml <= 3)", "把隨機共處誤認為熟識"),
       ("generator", "nh + at[0, i] if at[0, i] >= 0 else home[i]", "nh + max(at[0, i], 0)", "居住場所錯置"),
       ("generator", "seats = count + (kind != DORM)", "seats = count + 1", "寢室多算一席"),
       ("generator", "housed = (inst < 0) & ~dorm", "housed = inst < 0", "住宿生仍計入原生家庭"),
       ("generator", "u[0 if t == CLASS else 2, x]", "u[0, x]", "單元編組誤用班級亂數"),
       ("generator", "np.r_[rooms, others]", "np.r_[others, rooms]", "負責人與單元錯置"),
       ("generator", "p.nursery_p + p.sitter_p)", "p.sitter_p)", "托育比率未累加"),
       ("relations", "keep, zero = w.ml == 0,", "keep, zero = w.ml <= 1,", "緊急狀態仍允許第一固定分身點"),
       ("generator", "n, m = place_count(w), public_count(w)", "n, m = place_count(w), place_count(w)", "家庭商店的吸引力計入全部家人"),
       ("generator", "hC[host] += wC[moved] - 1", "hC[host] += wC[moved]", "經營者在容量中重複計入"),
       ("generator", "hQ[host] += wQ[moved] - 1", "hQ[host] += wQ[moved]", "經營者在名額中重複計入"),
       ("generator", "left[moved] -= 1", "left[moved] -= 0", "經營者未占用職位"),
       ("generator", "w[own[i]] = 0 ", "pass ", "可受僱於自家的商店"),
       ("generator", "free = x[~np.isin(home[x], home[sit >= 0])]", "free = x", "保母照顧自家的幼兒"),
       ("generator", "able[np.r_[te, cg].astype(int)] = False", "pass", "負責人兼任自家經營者"),
       ("generator", "x = x[np.sort(np.unique(home[x], return_index=True)[1])]", "pass", "同一家庭有兩名經營者"),
       ("generator", "ws[moved], SITTER", "NONE, SITTER", "移入的商店沒有營業別"),
       ("generator", "place[stay], place[moved] = nh + len(kind) + np.arange(len(stay)), host", "place[stay], place[moved] = nh + len(kind) + np.arange(len(stay)), host[::-1]", "員工到錯家庭"),
       ("generator", "(np.isin(vs, BUSINESS) & (vQ <= p.home_staff)).sum()", "np.isin(vs, BUSINESS).sum()", "可移入場所數未限制職位"),
       ("generator", "+ n_shop + n_studio      #", "+ n_shop      #", "所需職位漏計居家工作室"),
       ("structure", "return np.where(w.t != NONE, w.t, w.s)", "return w.s", "營業家庭不接受員工與顧客")]
KILL = """
import sys; sys.path.insert(0, sys.argv[1])
import warnings; warnings.simplefilter('ignore')
from sminet.reference import oracle as O; from sminet.core.params import *; from sminet.core.generator import generate; from sminet.core.axioms import check; from sminet.core import relations as derive; from sminet.core.structure import shares
from dataclasses import replace
d = Params()
sets = [d, d, d, replace(d, venue_pc=0.01, staff_rate=0.5), replace(d, venue_pc=0.01, staff_rate=0.5),
        replace(d, class_size=(3, 4, 5, 6, 7.5), fw_share=0.3),
        *[replace(d, ltc_p=(*[0] * 13, 0.3), jail_p=(*[0] * 3, *[0.1] * 11), dorm_p=0.8, cram_p=(0, 0.5, 0.9, 0.9, 0), nursery_p=0.4, sitter_p=0.4,
                  daycare_p=0.5, unit_size=(2.5, 3, 4, 6, 2, 1, 3), venue_pc=0.05, home_shop_p=0.9, studio_pc=0.05)] * 3,
        *[replace(d, age_w=(30, 1, 1, 2, 3, *[7] * 8, 7), stu_p=(0, *d.stu_p[1:]), nursery_p=0.1, sitter_p=0.8, unit_size=(4, 6, 10, 15, 5, 4, 8), home_shop_p=0.5, studio_pc=0.03)] * 2]
for s, p in enumerate(sets):
    G, l = O.gen(p, 220, s)
    try:
        w, l2 = generate(p, 220, s); H = O.from_world(w)
        same = l == l2 and all(getattr(G, x) == getattr(H, x) for x in ('g','r','o','k','typ','biz','C','Q','M'))
        ok = same and all(check(p, w).values())
        W = derive.contacts(w).tocoo()
        ok = ok and {(int(a),int(b)):int(c) for a,b,c in zip(W.row,W.col,W.data)} == O.contact_weights(H)
        ok = ok and all(abs(x - float(O.share(p, H, int(i), int(e), z))) < 1e-9 for z in range(3) for x, i, e in zip(shares(p, w, z), w.mi, w.me))
        A = derive.acquaintance(w).tocoo()
        ok = ok and {(int(a),int(b)) for a,b in zip(A.row,A.col)} == {(i,j) for i in H.P for j in H.P if i<j and O.acquainted(H,i,j)}
        ok = ok and set(derive.lockdown(w).ml.tolist()) == {0} and len(derive.lockdown(w).mi) == w.N
    except Exception: ok = False
    if not ok: print('KILLED'); break
else: print('SURVIVED')
"""


def _mut(m):
    """在程式副本中注入一個錯誤，並以KILL腳本檢查是否被偵測到；不影響原始檔案。"""
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(ROOT / "sminet", Path(d) / "sminet", ignore=shutil.ignore_patterns("__pycache__"))
        if m:
            f = Path(d) / "sminet" / "core" / f"{m[0]}.py"
            t = f.read_text("utf-8")
            if t.count(m[1]) < 1:
                return "NOTFOUND"
            f.write_text(t.replace(m[1], m[2]), "utf-8")
        o = subprocess.run([sys.executable, "-c", KILL, d], capture_output=True, text=True, cwd=d)
        return o.stdout.strip() or "ERROR " + o.stderr[-200:]


def t_mutants(pool):
    """第11項：每一個注入的錯誤都必須被偵測到，未修改的程式則必須通過。"""
    h = pool.map_async(_mut, [None] + MUT, chunksize=1)
    yield
    out = h.get()
    res = {m[3]: o for m, o in zip(MUT, out[1:])}
    record("11 程式突變測試", out[0] == "SURVIVED" and all(v == "KILLED" for v in res.values()), 原始程式=out[0],
           被偵測之錯誤=f"{sum(v == 'KILLED' for v in res.values())}/{len(MUT)}", 未偵測={k: v for k, v in res.items() if v != "KILLED"})


# ============ 12. 無塵室重現：僅依規範文字、未看過本程式者所寫的第三套實作 ============
def _clean(a):
    """以同一人口與種子執行core與clean_room，逐元素比對。"""
    N, s = a
    c = clean_module()
    try:
        G, _ = c.generate(N, s)
    except c.Infeasible:
        G = None
    try:
        w, lost = generate(p, N, s)
    except Infeasible:
        w = None
    if G is None or w is None:
        return G is None and w is None
    same = lambda t, G: all(t[k].values.tolist() == [list(x) for x in G[k]] for k in ("persons", "places", "mirrors"))
    return (same(encode(w), G) and lost == G["lost"]
            and derive.contact_degree(derive.contacts(w)).tolist() == list(c.degree(G))
            and derive.contact_degree(derive.contacts(derive.lockdown(w))).tolist() == list(c.lockdown_degree(G)))


def t_clean(pool):
    """第12項：與無塵室實作的比對。"""
    jobs = [(N, s) for N in (30, 100, 300, 1000) for s in range(20)] + [(3000, s) for s in range(4)]
    h = pool.map_async(_clean, jobs, chunksize=1)
    yield
    out = h.get()
    record("12 無塵室重現", all(out), 案例數=len(out), 結構_未實現數_接觸度_緊急狀態全部相同=sum(out), 人口規模="30至3,000")


# ============ 13. 規模與湧現性質（描述性，非通過條件） ============
def _scale(a):
    """生成一個網絡並量測其規模與湧現性質。"""
    N, s = a
    t = time.time()
    w, lost = generate(p, N, s)
    tg = time.time() - t
    W = derive.contacts(w)
    d = derive.contact_degree(W)
    cl, ca = derive.split_contacts(W, derive.acquaintance(w))
    S = derive.super_nodes(p, d)
    op = public_type(w) >= OPEN[0]                        # 含家庭商店
    n = place_count(w)
    shop, home = (np.isin(np.arange(w.N), w.mi[(w.ml == 0) & x[w.me]]) for x in (w.t != NONE, (w.t == NONE) & (w.s == HOME)))      # 營業家庭與一般家庭的同住者
    cust = np.bincount(w.me[w.ml >= 3], minlength=w.M)[w.t >= OPEN[0]]
    adult = (w.g >= 3) & (w.r != IN)                      # 交通部調查的對象：15歲以上，不含機構住民
    room = (w.C - np.bincount(w.me[w.ml <= 2], minlength=w.M))[op].sum()
    # 比率保留5位小數，使README再取到百分比的1位小數時，不會因兩次進位而偏差
    return dict(N=N, 種子=s, 場所數=w.M, 分身點數=len(w.mi), 未實現=lost, 生成秒數=round(tg, 2),
                平均固定數=round(fixed_count(w).mean(), 3), 全體外出率=round(float(w.o.mean()), 5), 十五歲以上外出率=round(float(w.o[adult].mean()), 5),
                十五歲以上造訪數0至4以上=[round(float((np.minimum(visit_target(w)[adult], 4) == j).mean()), 5) for j in range(5)],
                平均隨機數=round(w.k.mean(), 3), 最大隨機數=int(w.k.max()),
                接觸度平均=round(d.mean(), 1), 接觸度中位數=float(np.median(d)), 接觸度P99=round(float(np.percentile(d, 99)), 1), 接觸度最大=int(d.max()),
                緊密接觸度平均=round(derive.contact_degree(cl).mean(), 1), 緊急狀態接觸度平均=round(derive.contact_degree(derive.contacts(derive.lockdown(w))).mean(), 2),
                開放場所供需比=round(float(room / max(1, w.k.sum())), 2), 額滿之開放場所比率=round(float((n == w.C)[op].mean()), 5),
                業務員占人口=round(float((w.r == FW).mean()), 5), 業務員占超級節點=round(float((w.r[S] == FW).mean()), 5),
                業務員成為超級節點之機率=round(float(np.isin(np.flatnonzero(w.r == FW), S).mean()), 5),
                營業家庭數_保母家_工作室_家庭商店=[int((w.t == SITTER).sum()), int((w.t == DEPT).sum()), int((w.t >= OPEN[0]).sum())],
                每家庭商店顧客=round(float(cust.mean()), 1) if len(cust) else None,
                接觸度中位數_營業家庭_一般家庭=[float(np.median(d[x])) if x.any() else None for x in (shop, home)],
                獨居老人占人口=round(float((w.r == SE).mean()), 5), 公理全數成立=all(check(p, w).values()))


def t_scale(pool):
    """第13項：不同人口規模的描述性量測；通過條件只有公理全數成立。"""
    h = pool.map_async(_scale, ((30000, 1), (10000, 1), (10000, 2), (10000, 3), (3000, 1), (1000, 1)), chunksize=1)
    yield
    out = sorted(h.get(), key=lambda o: (o["N"], o["種子"]))
    record("13 規模與湧現性質", all(o["公理全數成立"] for o in out), 結果=out)


def _serial(name):
    """在子行程中執行一項檢測，回傳其紀錄。"""
    R.clear()
    globals()[name]()
    return dict(R)


def main():
    """並行執行全部檢測，寫出報告與結果檔；全部通過時回傳0。"""
    t0 = time.time()
    with Pool() as pool:                                  # 所有檢測共用同一行程池，不重複占用核心
        ser = [pool.apply_async(_serial, (n,)) for n in
               ("t_trace", "t_sets", "t_flow", "t_valid", "t_independence", "t_recover", "t_theorems", "t_theorem_faults")]
        par = [f(pool) for f in (t_scale, t_mutants, t_exhaustive, t_perturb, t_gendiff, t_extreme, t_gof, t_exact, t_clean)]
        for g in par:
            next(g)
        for h in ser:
            R.update(h.get())
        for g in par:
            next(g, None)
    R_sorted = dict(sorted(R.items(), key=lambda x: (int(re.match(r"\d+", x[0])[0]), x[0])))
    ok = all(v["pass"] for v in R_sorted.values())
    (OUT / "驗證結果.json").write_text(json.dumps({"程式指紋": fingerprint(), **R_sorted}, ensure_ascii=False, indent=1, default=str), "utf-8")
    L = ["# 驗證報告（由verify.py自動產生，請勿手動修改）", "",
         f"執行時間{time.strftime('%Y-%m-%d %H:%M')}，總耗時{time.time() - t0:.0f}秒，Python {sys.version.split()[0]}，NumPy {np.__version__}。"
         f"總結：**{'全部通過' if ok else '有項目失敗'}**（{sum(v['pass'] for v in R_sorted.values())}/{len(R_sorted)}）。", "",
         "| 檢測項目 | 結果 | 量測值 |", "|:--|:-:|:-----|"]
    for k, v in R_sorted.items():
        if k.startswith("13"):
            continue
        info = "；".join(f"{a}：{b}" for a, b in v.items() if a != "pass")
        L.append(f"| {k} | {'通過' if v['pass'] else '**失敗**'} | {info} |")
    L += ["", "## 規模與湧現性質（描述性量測）", ""]
    out = R_sorted["13 規模與湧現性質"]["結果"]
    L += ["| 量測 | " + " | ".join(f"N={o['N']:,}（種子{o['種子']}）" for o in out) + " |", "|:--|" + "--:|" * len(out)]
    L += [f"| {k} | " + " | ".join(str(o[k]) for o in out) + " |" for k in list(out[0])[2:]]
    (OUT / "驗證報告.md").write_text("\n".join(L) + "\n", "utf-8")
    print("總結", ok, round(time.time() - t0), "秒")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
