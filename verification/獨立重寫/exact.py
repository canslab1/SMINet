"""Independent re-implementation of the contact-network generator, written only from the paper.

Standard library and NumPy only.  Every place where the paper is silent or ambiguous is a key of OPT; the
default is the reading I consider most natural, the alternatives are used only to measure what depends on it.
"""
import math
import sys
from fractions import Fraction as Fr

import numpy as np

# ---------------------------------------------------------------- parameters (Appendix B); exact decimals as strings
Q_AGE = [833.8, 1203.0, 569.0, 968.6, 1094.4, 1442.3, 1562.0, 1563.0, 1887.6, 2003.2, 1737.5, 1774.0, 1768.9, 4806.1]
Q_HH = [15.62, 33.55, 23.68, 17.08, 6.12, 2.76, 0.81, 0.24, 0.14]
CHI = Fr("0.156")
P_STU = [0.666, 1.0, 1.0, 0.904, 0.505, 0.061] + [0.0] * 8
Q_LEV = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0.637, 0.363], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1]]
C_LEV = [Fr(s) for s in ("20", "23.0", "26.3", "31.2", "40")]
P_EMP = [0, 0, 0, 0.891, 0.876, 0.931, 0.891, 0.901, 0.874, 0.833, 0.786, 0.627, 0.435, 0.105]
Q_TEAM = [1018, 3701, 6926]
I_TEAM = [(1, 1), (2, 9), (10, 29)]
PHI_SALES = 0.05
P_LTC = [0.0] * 13 + [0.0205]
P_JAIL = [0, 0, 0, 0, 0.0060, 0.0060, 0.0046, 0.0046, 0.0043, 0.0043, 0.0030, 0.0030, 0.0019, 0.0006]
P_DORM = 0.467
P_CRAM = [0, 0.53, 0.429, 0.196, 0]
P_NUR, P_SIT, P_DAY = 0.141, 0.103, 0.0118
# dorm, long-term care, prison, cram school, nursery, sitter, day care
C_UNIT = [Fr(s) for s in ("4", "6", "10", "15", "5", "1.03", "8")]
PI_OUT = [0.545, 0.80, 1.0, 0.863, 0.863, 0.517, 0.554, 0.554, 1.0, 1.0, 0.0, 1.0, 0.517]
PI_CHILD = 1.0
MU = [1, 2, 3, 2, 2, 1, 1, 1, 2, 2, 1, 2, 1]
SIGMA = [0, 0, 0.35, 0.35, 0, 0, 0, 0, 0, 0, 0, 0, 0]
F_LO = [1, 2, 2, 1, 2, 1, 1, 1, 2, 2, 1, 2, 1]
F_HI = [1, 3, 3, 3, 2, 1, 1, 1, 2, 2, 1, 2, 1]
W_FIX = [
    [[12], [12, 7, 3], [12, 7, 3], [12, 8, 3], [12, 4], [12], [12], [12], [12, 7], [12, 7], [12], [12, 8], [12]],
    [[2], [2, 5, 2], [2, 5, 2], [2, 6, 2], [2, 4], [2], [2], [2], [2, 3], [2, 3], [2], [2, 6], [2]],
    [[2], [2, 1, 1], [2, 1, 1], [2, 1, 1], [2, 1], [2], [2], [2], [2, 1], [2, 1], [2], [2, 1], [2]],
]
Q_MIN = [Fr("0.02"), Fr(1), Fr(1)]
BUDGET = [
    [1] * 13,  # the time budget, 1 day; given in the text of step 15, absent from Table 18
    [6, 19, 22, 23, 44, 18, 12, 10, 9, 9, 6, 23, 17],
    [5, 11, 17, 17, 44, 14, 11, 9, 6, 8, 5, 17, 16],
]
ALPHA = [2.5] * 4 + [1.5] + [2.5] * 8
DELTA, GAMMA = 1.0, 1.0
NU = Fr("0.025")
BETA, C_MIN, C_MAX = 2.0, 10, 1000
Q_TYPE = [30, 30, 10, 5, 5, 5, 2, 4, 1, 2, 4]
J_TYPE = [(10, 400), (10, 200), (10, 120), (10, 160), (10, 120), (40, 120), (100, 1000), (100, 1000), (100, 600),
          (100, 600), (200, 1000)]
RHO, Q_CAP, G_DEPT = Fr("0.05"), 29, 4
ETA, NU_W, Q_HOME = Fr("0.20"), Fr("0.008"), 4
RESERVE = 33

# roles, in the order of Table 4
(R_BABY, R_STU, R_TEACH, R_OFFICE, R_SALES, R_HOME, R_ELDER, R_ALONE, R_CHILD, R_DAY, R_INST, R_CARE, R_OWNER) = range(13)
PUB, CLUB, RINK, DEPT = 3, 4, 8, 11  # type codes: 0-10 are the open venues of Table 9, 11 is a department
FORBID = {R_BABY: (PUB, CLUB), R_STU: (PUB,), R_TEACH: (CLUB,), R_OFFICE: (CLUB,), R_SALES: (CLUB,), R_HOME: (CLUB,),
          R_ELDER: (PUB, CLUB, RINK), R_ALONE: (PUB, CLUB, RINK), R_CHILD: (PUB, CLUB), R_DAY: (PUB, CLUB, RINK),
          R_INST: tuple(range(11)), R_CARE: (CLUB,), R_OWNER: (CLUB,)}

OPT = dict(
    owner_round="round",      # rounding of 20% of the venues and of 8 per 1,000 people: round | ceil | floor
    sitter_demand=False,      # do sitters count in the job demand D of eq. (8)?
    skipped="keep",           # a candidate skipped as a sitter: keep (may own a shop or studio) | drop
    order16="place",          # candidate order in step 16: place (final place number) | generation; the draft read by the author of this file did not say which
    label="visit",            # label of a random mirror: visit (2 + ordinal of the visit) | realised (order of assignment)
    inst_order="ltc",         # who is first in the cumulative interval of draw 1b: ltc | jail
    last_household="cut",     # single- or multi-person status of the last household: cut (after truncation) | drawn
    teacher_studio=True,      # may teachers take jobs in studios moved into homes?
    care_order="nursery",     # draw 5b: nursery first | sitter first
    batch2="merged",          # second batch: merged by person number | sales first
)


class Infeasible(Exception):
    pass


def ceil_fr(x):
    return -((-x.numerator) // x.denominator)


def round_half_up(x):
    return (2 * x.numerator + x.denominator) // (2 * x.denominator)


def pick(weights, u):
    """First class whose cumulative weight exceeds u * total (Appendix A); u may be an array."""
    w = np.asarray(weights, dtype=float)
    cum = np.cumsum(w)
    idx = np.searchsorted(cum, np.asarray(u) * cum[-1], side="right")
    return np.minimum(idx, np.flatnonzero(w > 0)[-1])


def norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def fixed_count_weights(role):
    lo, hi, mu, sd = F_LO[role], F_HI[role], MU[role], SIGMA[role]
    return [norm_cdf((x + 0.5 - mu) / sd) - norm_cdf((x - 0.5 - mu) / sd) for x in range(lo, hi + 1)]


def k_max(role, f):
    caps = []
    for d in range(3):
        used = sum(W_FIX[d][role][:f])
        caps.append(math.floor((Fr(BUDGET[d][role]) - Q_MIN[d] * used) / Q_MIN[d]))
    return max(0, min(caps)), caps


def order_by(ids, u):
    """ids sorted by their own random number, ties by the smaller number."""
    ids = np.asarray(ids, dtype=np.int64)
    return ids[np.lexsort((ids, u[ids]))]


def generate(N, seed, **opt):
    o = dict(OPT, **opt)
    rng = lambda t: np.random.default_rng([seed, t])
    everyone = np.arange(N)

    # ---- step 1: age and institutions
    r = rng(1); u1a, u1b = r.random(N), r.random(N)
    age = pick(Q_AGE, u1a)
    pl, pj = np.array(P_LTC)[age], np.array(P_JAIL)[age]
    if o["inst_order"] == "ltc":
        ltc = u1b < pl
        jail = ~ltc & (u1b < pl + pj)
    else:
        jail = u1b < pj
        ltc = ~jail & (u1b < pl + pj)
    inst = ltc | jail

    # ---- step 2: school, level, dormitory, cram school
    r = rng(4); u4 = [r.random(N) for _ in range(4)]
    student = ~inst & (u4[0] < np.array(P_STU)[age])
    level = np.full(N, -1)
    for a in range(6):
        m = student & (age == a)
        level[m] = pick(Q_LEV[a], u4[1][m])
    dorm = student & (level == 4) & (u4[2] < P_DORM)
    cram = student & (u4[3] < np.where(level >= 0, np.array(P_CRAM + [0.0])[level], 0.0))

    # ---- step 3: household sizes
    at_home = ~inst & ~dorm
    n_home = int(at_home.sum())
    sizes, drawn, total, r = [], [], 0, rng(2)
    while total < n_home:
        x = int(pick(Q_HH, r.random())) + 1
        drawn.append(x)
        sizes.append(min(x, n_home - total))
        total += sizes[-1]
    sizes = np.array(sizes, dtype=np.int64)
    H = len(sizes)
    status = sizes if o["last_household"] == "cut" else np.array(drawn, dtype=np.int64)

    # ---- step 4: household members (Algorithm 2)
    r = rng(3); u3 = [r.random(N) for _ in range(3)]
    single, multi = np.flatnonzero(status == 1), np.flatnonzero(status > 1)
    home = np.full(N, -1)
    elders = np.flatnonzero(at_home & (age == 13))
    n_alone = min(round_half_up(CHI * int((age == 13).sum())), len(single), len(elders))
    chosen = order_by(elders, u3[0])[:n_alone]
    working_age = order_by(np.flatnonzero(at_home & (age >= 4) & (age <= 12)), u3[0])
    need = len(single) - n_alone
    if len(working_age) < need:
        raise Infeasible("F-1")
    home[chosen] = single[:n_alone]
    home[working_age[:need]] = single[n_alone:]
    adults = order_by(np.flatnonzero(at_home & (age >= 4) & (home < 0)), u3[1])
    if len(adults) < len(multi):
        raise Infeasible("F-2")
    home[adults[:len(multi)]] = multi
    rest = order_by(np.flatnonzero(at_home & (home < 0)), u3[2])
    free = sizes - np.bincount(home[home >= 0], minlength=H)
    home[rest] = np.repeat(np.arange(H), free)

    # ---- step 5: employment and roles of those without a job
    r = rng(5); u5a, u5b = r.random(N), r.random(N)
    role = np.full(N, -1)
    role[inst], role[student] = R_INST, R_STU
    other = ~inst & ~student
    employed = other & (u5a < np.array(P_EMP, dtype=float)[age])
    jobless = other & ~employed
    young = jobless & (age == 0)
    if o["care_order"] == "nursery":
        nursery = young & (u5b < P_NUR)
        sitter = young & ~nursery & (u5b < P_NUR + P_SIT)
    else:
        sitter = young & (u5b < P_SIT)
        nursery = young & ~sitter & (u5b < P_NUR + P_SIT)
    role[young] = R_BABY
    role[nursery | sitter] = R_CHILD
    role[jobless & (age >= 3) & (age <= 12)] = R_HOME
    old = jobless & (age == 13)
    alone = np.zeros(N, dtype=bool)
    alone[old] = status[home[old]] == 1
    daycare = old & ~alone & (u5b < P_DAY)
    role[old] = R_ELDER
    role[alone], role[daycare] = R_ALONE, R_DAY

    # ---- step 6: classes, rooms and care units; places are numbered households first, then the units
    r = rng(6); u6 = [r.random(N) for _ in range(3)]
    cap = list(int(x) for x in sizes)
    quota = list(cap)
    mirrors = {}  # (person, place) -> label, fixed mirrors only

    def group(members, size, u):
        members = np.flatnonzero(members)
        m = ceil_fr(Fr(len(members)) / size)
        return [order_by(members, u)[x::m] for x in range(m)]

    units = [("dorm", g) for g in group(dorm, C_UNIT[0], u6[2])]
    units += [("ltc", g) for g in group(ltc, C_UNIT[1], u6[2])]
    units += [("jail", g) for g in group(jail, C_UNIT[2], u6[2])]
    for lv in range(5):
        units += [("class", g) for g in group(student & (level == lv), C_LEV[lv], u6[0])]
    for lv in range(5):
        units += [("cram", g) for g in group(cram & (level == lv), C_UNIT[3], u6[2])]
    units += [("nursery", g) for g in group(nursery, C_UNIT[4], u6[2])]
    units += [("daycare", g) for g in group(daycare, C_UNIT[6], u6[2])]
    sitter_groups = group(sitter, C_UNIT[5], u6[2])

    root = home.copy()
    leaders = order_by(np.flatnonzero(employed & (age >= 5) & (age <= 12)), u6[1])
    classes = [H + j for j, (kind, _) in enumerate(units) if kind == "class"]
    cares = [H + j for j, (kind, _) in enumerate(units) if kind not in ("class", "dorm")]
    if len(leaders) < len(classes) + len(cares):
        raise Infeasible("F-3")
    leader_of = {}
    for i, e in zip(leaders, classes + cares):
        leader_of[e] = int(i)
        role[i] = R_TEACH if units[e - H][0] == "class" else R_CARE
    for j, (kind, g) in enumerate(units):
        e = H + j
        label = {"dorm": 0, "ltc": 0, "jail": 0, "cram": 2}.get(kind, 1)
        for i in g:
            if label == 0:
                root[i] = e
            else:
                mirrors[int(i), e] = label
        if e in leader_of:
            mirrors[leader_of[e], e] = 1
        n = len(g) + (e in leader_of)
        cap.append(n); quota.append(n)

    # ---- step 7: open venues
    n_open = ceil_fr(NU * N)
    r = rng(9); u9a, u9b = r.random(n_open), r.random(n_open)
    grid = np.arange(C_MIN, C_MAX + 1)
    v_cap = grid[pick(grid.astype(float) ** -BETA, u9a)]
    v_type = np.array([int(pick([w if lo <= c <= hi else 0 for w, (lo, hi) in zip(Q_TYPE, J_TYPE)], u))
                       for c, u in zip(v_cap, u9b)], dtype=np.int64)
    v_job = np.array([min(ceil_fr(RHO * int(c)), Q_CAP) for c in v_cap], dtype=np.int64)

    # ---- step 8: people who work at home
    u15 = rng(15).random(N)
    candidates, seen = [], set()
    for i in order_by(np.flatnonzero(employed & (age >= 4) & (role < 0)), u15):
        if home[i] not in seen:
            seen.add(home[i]); candidates.append(int(i))
    rnd = {"round": round_half_up, "ceil": ceil_fr, "floor": math.floor}[o["owner_round"]]
    sends = set(int(h) for h in home[sitter])
    sitters, left = [], []
    for i in candidates:
        if len(sitters) < len(sitter_groups):
            if home[i] not in sends:
                sitters.append(i); continue
            if o["skipped"] == "drop":
                continue
        left.append(i)
    if len(sitters) < len(sitter_groups):
        raise Infeasible("F-4")
    shops = np.flatnonzero((v_type <= 2) & (v_job <= Q_HOME))
    n_shop = min(rnd(ETA * n_open), len(shops), len(left))
    shopkeepers, left = left[:n_shop], left[n_shop:]
    n_studio = min(rnd(NU_W * N), len(left))
    studio_owners = left[:n_studio]
    owners = sitters + shopkeepers + studio_owners
    role[owners] = R_OWNER
    for i, g in zip(sitters, sitter_groups):
        h = int(home[i])
        cap[h] += len(g); quota[h] += len(g)
        for c in g:
            mirrors[int(c), h] = 1

    # ---- step 9: travelling sales people and office workers
    u7 = rng(7).random(N)
    m = employed & (role < 0)
    role[m & (u7 < PHI_SALES)] = R_SALES
    role[m & (role < 0)] = R_OFFICE

    # ---- step 10: number of fixed mirrors
    u8 = rng(8).random(N)
    f = np.array(MU)[role] + cram
    for rr in (R_TEACH, R_OFFICE):
        m = role == rr
        f[m] = F_LO[rr] + pick(fixed_count_weights(rr), u8[m])

    # ---- step 11: departments
    n_teach = int((f[role == R_TEACH] - 2).sum())
    demand = int((f[role == R_OFFICE] - 1).sum()) + int((role == R_SALES).sum()) + n_teach + n_shop + n_studio
    if o["sitter_demand"]:
        demand += len(sitters)
    sizes_d, w_d = [], []
    for q, (lo, hi) in zip(Q_TEAM, I_TEAM):
        for x in range(lo, hi + 1):
            sizes_d.append(x); w_d.append(q / ((lo + hi) / 2) / (hi - lo + 1))
    d_job, s, small, s_open, r = [], 0, 0, int(v_job.sum()), rng(10)
    while not (s >= n_teach + n_studio + RESERVE and s + s_open >= demand + RESERVE and small >= n_studio):
        x = sizes_d[int(pick(w_d, r.random()))]
        d_job.append(x); s += x; small += x <= Q_HOME
    d_job = np.array(d_job, dtype=np.int64)
    n_dept = len(d_job)

    # ---- step 12: move small venues and departments into homes
    w_type = np.concatenate([v_type, np.full(n_dept, DEPT)])
    w_job = np.concatenate([v_job, d_job])
    w_cap = np.concatenate([v_cap, d_job + G_DEPT])
    nw = len(w_job)
    w_place = np.full(nw, -1)
    in_home = {}  # household -> workplace moved there
    occupied = np.zeros(nw, dtype=np.int64)  # posts taken
    u16, u17 = rng(16).random(n_open), rng(17).random(n_dept)
    pairs = list(zip(shopkeepers, order_by(shops, u16)))
    pairs += list(zip(studio_owners, n_open + order_by(np.flatnonzero(d_job <= Q_HOME), u17)))
    for i, w in pairs:
        h, w = int(home[i]), int(w)
        w_place[w] = h; in_home[h] = w
        cap[h] += int(w_cap[w]) - 1; quota[h] += int(w_job[w]) - 1
        occupied[w] = 1
    moved = w_place >= 0
    for w in range(nw):
        if w_place[w] < 0:
            w_place[w] = len(cap)
            cap.append(int(w_cap[w])); quota.append(int(w_job[w]))

    # ---- step 13: assign jobs (Algorithm 3)
    vacant = w_job - occupied
    jobs = [[] for _ in range(N)]
    teach_ok = w_type == DEPT
    if not o["teacher_studio"]:
        teach_ok &= ~moved
    second = [(i, 2) for i in np.flatnonzero((role == R_TEACH) & (f == 3))]
    sales, office = np.flatnonzero(role == R_SALES), np.flatnonzero((role == R_OFFICE) & (f >= 2))
    first = np.sort(np.concatenate([sales, office])) if o["batch2"] == "merged" else np.concatenate([sales, office])
    todo = second + [(i, 1) for i in first] + [(i, 2) for i in np.flatnonzero((role == R_OFFICE) & (f == 3))]
    u11 = rng(11).random(len(todo))
    for (i, label), u in zip(todo, u11):
        w = vacant * teach_ok if role[i] == R_TEACH else vacant.copy()
        w[jobs[i]] = 0
        own = in_home.get(int(home[i]))
        if own is not None:
            w[own] = 0
        e = int(pick(w, u))
        assert w[e] > 0
        vacant[e] -= 1
        jobs[i].append(e)
        mirrors[int(i), int(w_place[e])] = label

    # ---- step 14: who goes out today
    u14 = rng(14).random(N)
    p_out = np.array(PI_OUT)[role]
    p_out[(role == R_STU) & (age <= 2)] = PI_CHILD
    out = u14 < p_out

    # ---- step 15: number of random visits
    u12 = rng(12).random(N)
    k = np.zeros(N, dtype=np.int64)
    for rr, ff in sorted(set(zip(role[out].tolist(), f[out].tolist()))):
        m = out & (role == rr) & (f == ff)
        xs = np.arange(max(1, ff - 1), ff - 1 + k_max(rr, ff)[0] + 1)
        k[m] = xs[pick(xs.astype(float) ** -ALPHA[rr], u12[m])] - (ff - 1)

    # ---- step 16: choose the places visited (Algorithm 4)
    present = occupied.copy()  # the owner is always there; relatives are not counted
    for i in np.flatnonzero(out):
        for e in jobs[i]:
            present[e] += 1
    T = int(k.sum())
    r = rng(13); u13a, u13b = r.random(T), r.random(T)
    owner_of = np.repeat(everyone, k)
    ordinal = np.arange(T) - np.repeat(np.cumsum(k) - k, k) + 1
    allow = np.ones((13, 12), dtype=bool)
    for rr, types in FORBID.items():
        allow[rr, list(types)] = False
        allow[rr, DEPT] = rr == R_SALES
    perm = np.arange(nw) if o["order16"] == "generation" else np.argsort(w_place)
    p_type, p_cap, p_present = w_type[perm], w_cap[perm], present[perm]
    role_ok = allow[:, p_type]
    where = np.empty(nw, dtype=np.int64); where[perm] = np.arange(nw)
    been = {}
    lost, random_mirrors, realised = 0, {}, np.zeros(N, dtype=np.int64)
    for v in np.lexsort((np.arange(T), u13a)):
        i = int(owner_of[v])
        if i not in been:
            own = in_home.get(int(home[i])) if home[i] >= 0 else None
            been[i] = [int(where[e]) for e in jobs[i] + ([own] if own is not None else [])]
        w = np.where(role_ok[role[i]] & (p_present < p_cap), (p_present + DELTA) ** GAMMA, 0.0)
        w[been[i]] = 0.0
        if not w.any():
            lost += 1; continue
        e = int(pick(w, u13b[v]))
        p_present[e] += 1
        been[i].append(e)
        realised[i] += 1
        random_mirrors[i, int(w_place[perm[e]])] = 2 + int(ordinal[v] if o["label"] == "visit" else realised[i])

    # ---- the network of the day
    keep = {(i, e): lab for (i, e), lab in mirrors.items() if out[i]}
    keep.update(random_mirrors)
    keep.update({(int(i), int(root[i])): 0 for i in everyone})
    keys = sorted(keep)
    arr = np.array([(i, e, keep[i, e]) for i, e in keys], dtype=np.int64).reshape(-1, 3)
    return dict(age=age.astype(np.int64), role=role.astype(np.int64), out=out.astype(np.int64), k=k,
                capacity=np.array(cap, dtype=np.int64), quota=np.array(quota, dtype=np.int64),
                person=arr[:, 0], place=arr[:, 1], label=arr[:, 2], lost=np.int64(lost)), dict(
        H=H, n_open=n_open, n_dept=n_dept, n_sitter=len(sitters), n_shop=n_shop, n_studio=n_studio, demand=demand,
        s_open=s_open, s_dept=int(d_job.sum()), v_type=v_type, v_cap=v_cap, sizes=sizes, f=f, inst=inst, home=home,
        fixed_all=mirrors, w_place=w_place, level=level, T=T)


# ---------------------------------------------------------------- checks and Table 14
def check(net, info, N):
    p, e, lab = net["person"], net["place"], net["label"]
    M = len(net["capacity"])
    n = np.bincount(e, minlength=M)
    fixed_all = np.bincount([x[1] for x in info["fixed_all"]], minlength=M) if info["fixed_all"] else np.zeros(M, int)
    fixed_all = fixed_all + np.bincount(e[lab == 0], minlength=M)
    assert (np.bincount(p[lab == 0], minlength=N) == 1).all()
    assert len(set(zip(p.tolist(), e.tolist()))) == len(p)
    assert (n <= net["capacity"]).all() and (fixed_all <= net["quota"]).all() and (net["quota"] <= net["capacity"]).all()
    assert (net["role"] >= 0).all()
    assert (lab > 2).sum() + net["lost"] == net["k"].sum()
    adult = np.zeros(info["H"], int)
    np.add.at(adult, info["home"][(net["age"] >= 4) & (info["home"] >= 0)], 1)
    assert (adult >= 1).all()


def contact_masks(p, e, N, M):
    place = [0] * M
    for i, x in zip(p.tolist(), e.tolist()):
        place[x] |= 1 << i
    c = [0] * N
    for i, x in zip(p.tolist(), e.tolist()):
        c[i] |= place[x]
    return [m & ~(1 << i) for i, m in enumerate(c)]


def bits(m, N):
    b = np.unpackbits(np.frombuffer(m.to_bytes((N + 7) // 8, "little"), dtype=np.uint8), bitorder="little")
    return np.flatnonzero(b).tolist()


def indicators(net, info, N, seed):
    p, e, lab, M = net["person"], net["place"], net["label"], len(net["capacity"])
    visited = np.bincount(p, minlength=N) - 1
    g = visited[(net["age"] >= 3) & (net["role"] != R_INST)]
    c = contact_masks(p, e, N, M)
    deg = np.array([m.bit_count() for m in c])
    fx = lab <= 2
    close = np.array([m.bit_count() for m in contact_masks(p[fx], e[fx], N, M)])
    rt = lab == 0
    emerg = np.array([m.bit_count() for m in contact_masks(p[rt], e[rt], N, M)])
    todo, best = (1 << N) - 1, 0
    while todo:
        front = todo & -todo; comp = front
        while front:
            nxt = 0
            for j in bits(front, N):
                nxt |= c[j]
            front = nxt & ~comp; comp |= front
        todo &= ~comp
        if comp.bit_count() > best.bit_count():
            best = comp
    rs = np.random.default_rng([seed, 999])
    cc = []
    for i in rs.choice(N, 400, replace=False).tolist():
        d = c[i].bit_count()
        cc.append(sum((c[j] & c[i]).bit_count() for j in bits(c[i], N)) / (d * (d - 1)) if d >= 2 else 0.0)
    members = bits(best, N)
    tot = cnt = 0
    for s in rs.choice(members, 60, replace=False).tolist():
        front = comp = 1 << s; dist = 0
        while front:
            nxt = 0
            for j in bits(front, N):
                nxt |= c[j]
            front = nxt & ~comp; comp |= front; dist += 1
            tot += dist * front.bit_count(); cnt += front.bit_count()
    top = np.sort(deg)[::-1]
    return [100 * (g == 0).mean(), 100 * (g == 1).mean(), 100 * (g >= 2).mean(), fx.sum() / N, (~fx).sum() / N, M,
            deg.mean(), np.median(deg), close.mean(), emerg.mean(), 100 * len(members) / N, np.mean(cc), tot / cnt,
            100 * top[:N // 5].sum() / top.sum(), float(net["lost"])]


CASES = [(10, 0), (30, 1), (100, 2), (300, 3), (300, 4), (1000, 5), (1000, 6), (3000, 7), (10000, 8), (10000, 9)]

if __name__ == "__main__":
    folder = sys.path[0] if len(sys.argv) < 2 else sys.argv[1]
    for N, seed in CASES:
        try:
            net, info = generate(N, seed)
        except Infeasible as x:
            print(N, seed, "infeasible:", x); continue
        check(net, info, N)
        np.savez(f"{folder}/net_{N}_{seed}.npz", **net)
        print(N, seed, "places", len(net["capacity"]), "mirrors", len(net["person"]), "lost", int(net["lost"]),
              {a: info[a] for a in ("H", "n_open", "n_dept", "n_sitter", "n_shop", "n_studio", "demand", "s_open", "s_dept", "T")})
