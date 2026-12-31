"""核心：可重現性、公理、合法性條件與對照組一致性。"""
import hashlib
from dataclasses import replace
import numpy as np
import pytest
from sminet.core.axioms import check
from sminet.core.generator import dtn_weights, generate, inv, pl_weights, team_weights
from sminet.core.params import CG, DEPT, DORM, HOME, IN, JAIL, LTC, NONE, NU, OPEN, OW, RESIDENCE, SITTER, ST, TE, Params, validate
from sminet.core.relations import contact_degree, contacts, lockdown
from sminet.core.structure import World, kmax, place_count, public_capacity, public_count, public_type, resident_count, shares, visit_target
from sminet.reference import clean_room, oracle

P = Params()


def test_same_seed_same_network():
    """跨平台、跨版本的回歸雜湊；若改變，代表模型輸出已改變。"""
    h = hashlib.sha256()
    for n, s in ((300, 1), (1000, 2), (3000, 3)):
        w, lost = generate(P, n, s)
        for a in w.__dataclass_fields__:
            h.update(getattr(w, a).astype("<i8").tobytes())
        h.update(str(lost).encode())
    assert h.hexdigest()[:24] == "0b8fc8e443e918b2e3441df5"


@pytest.mark.parametrize("n,seed", [(100, 0), (500, 3), (2000, 5)])
def test_axioms_hold(n, seed):
    assert all(v is True for v in check(P, generate(P, n, seed)[0]).values())


@pytest.mark.parametrize("n,seed", [(60, 0), (200, 1)])
def test_three_implementations_agree(n, seed):
    w, lost = generate(P, n, seed)
    G, lost2 = oracle.gen(P, n, seed)
    H, _ = clean_room.generate(n, seed)
    M = {(int(i), int(e)): int(x) for i, e, x in zip(w.mi, w.me, w.ml)}
    assert M == G.M == {(i, e): x for i, e, x in H["mirrors"]}
    assert lost == lost2 == H["lost"]


def test_progress_callback_does_not_change_result():
    seen = []
    a, b = generate(P, 500, 2)[0], generate(P, 500, 2, progress=seen.append)[0]
    assert a == b and len(seen) > 10 and seen == sorted(seen)


def test_time_shares_sum_to_one_day():
    w, _ = generate(P, 500, 4)
    assert np.allclose(np.bincount(w.mi, shares(P, w, 0)), 1)


@pytest.mark.parametrize("bad", [dict(delta=0.0), dict(c_max=2000), dict(solo_elder=1.5), dict(q_min=(0, 1, 1))])
def test_invalid_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        validate(replace(P, **bad))


def test_outing_rate_matches_survey():
    """15歲以上整體外出率須落在交通部調查的範圍附近（2022年73.4%、2020年76.2%）。"""
    r = [generate(P, 10000, s)[0] for s in range(3)]
    assert 0.734 < np.mean([w.o[w.g >= 3].mean() for w in r]) < 0.762


def test_people_at_home_have_only_the_root_mirror():
    w, _ = generate(P, 2000, 6)
    n = np.bincount(w.mi, minlength=w.N)
    assert (n[w.o == 0] == 1).all() and (visit_target(w)[w.o == 1] >= 1).all() and (w.k[w.o == 0] == 0).all()


def test_cutoffs():
    assert [kmax(P, r, f) for r, f in ((3, 2), (4, 2), (7, 1), (12, 1))] == [14, 34, 7, 14]


def test_inverse_sampling_at_cumulative_boundaries():
    """D-10：在累積機率邊界附近，inv須等於條文的字面算法（以未正規化權重累加，取第一個嚴格大於u·總和者）。"""
    for w in (pl_weights(2.0, 10, 1000), pl_weights(2.5, 1, 15), dtn_weights(2.0, 0.5, 1, 3), team_weights(P), np.array([0, 3, 0, 0, 1, 0.0])):
        c = np.cumsum(w)
        us = np.unique(np.clip([b / c[-1] + k * 2.0 ** -53 for b in c for k in range(-4, 5)], 0, 1 - 2.0 ** -53))
        last = int(np.flatnonzero(w)[-1])
        literal = [next((j for j, x in enumerate(c) if x > u * c[-1]), last) for u in us]
        assert inv(w, us).tolist() == literal
        assert all(w[j] > 0 for j in literal)


@pytest.mark.parametrize("w", [[0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0]])
def test_inverse_sampling_rejects_bad_totals(w):
    with pytest.raises(ValueError):
        inv(w, 0.5)


def test_integer_and_float_parameters_agree():
    """以整數給定的γ、δ不得因整數溢位而改變結果。"""
    a, b = (generate(replace(P, gamma=g, delta=d), 3000, 1)[0] for g, d in ((10, 2), (10.0, 2.0)))
    assert a == b


def test_lockdown_leaves_only_roommates():
    """D-15、T-16：緊急狀態下每人只留根分身點，接觸度等於同住人數減1。"""
    w, _ = generate(P, 3000, 4)
    lock = lockdown(w)
    d, n = contact_degree(contacts(lock)), place_count(lock)
    assert len(lock.mi) == w.N and (lock.ml == 0).all() and np.isin(lock.s[lock.me], RESIDENCE).all()
    root = np.empty(w.N, int)
    root[lock.mi] = lock.me
    assert (d == n[root] - 1).all() and d.mean() < contact_degree(contacts(w)).mean() / 10


def _append(w, role, out, *places):
    """在網絡w末端加入一名30–34歲、獨自住在新家庭的role角色；places為其工作場所(型別, 標籤)，每處的容量與名額皆為1。"""
    n, m = len(w.g), len(w.s)
    add = lambda a, *x: np.append(a, np.array(x, dtype=np.int64))
    kinds, labels = [HOME, *(k for k, _ in places)], [0, *(x for _, x in places)]
    ones = [1] * len(kinds)
    return World(add(w.g, 6), add(w.r, role), add(w.o, out), add(w.k, 0), add(w.s, *kinds), add(w.t, *[NONE] * len(kinds)), add(w.C, *ones),
                 add(w.Q, *ones), add(w.mi, *[n] * len(kinds)), add(w.me, *range(m, m + len(kinds))), add(w.ml, *labels))


@pytest.mark.parametrize("axiom,change", [
    ("A-17", lambda w: _append(w, TE, 0)), ("A-17", lambda w: _append(w, CG, 0)), ("A-11", lambda w: _append(w, CG, 1, (LTC, 1)))])
def test_staff_attend_and_rooms_are_occupied(axiom, change):
    """A-17：教師與照顧人員必定到場；A-11：長照寢室至少有一名住民。違反者只由該條公理攔下，兩套判定相同。"""
    w = change(generate(P, 300, 1)[0])
    a = check(P, w)
    assert [k for k, v in a.items() if v is not True] == [axiom]
    assert a == oracle.axioms(P, oracle.from_world(w))


def test_inmates_stay_and_boarders_skip_cram_school():
    """A-17：機構住民不外出；A-14：住宿生沒有第二固定分身點。"""
    w = generate(P, 3000, 1)[0]
    i = int(np.flatnonzero(w.r == IN)[0])
    w.o[i], w.k[i] = 1, 1
    assert check(P, w)["A-17"] is False and oracle.axioms(P, oracle.from_world(w))["A-17"] is False
    w = generate(P, 3000, 1)[0]
    root = w.ml == 0
    j = np.flatnonzero((w.ml == 1) & np.isin(w.mi, w.mi[root & (w.s[w.me] == DORM)]))[0]
    w.ml[j] = 2
    assert check(P, w)["A-14"] is False and oracle.axioms(P, oracle.from_world(w))["A-14"] is False


def test_everyone_has_exactly_one_residence():
    """R-38、T-01：每人只有一個居住場所，即根分身點；住宿生的是寢室，且不計入任何家庭。"""
    w, _ = generate(P, 3000, 4)
    root = w.ml == 0
    assert (np.bincount(w.mi[root], minlength=w.N) == 1).all() and np.isin(w.s[w.me[root]], RESIDENCE).all()
    other = np.flatnonzero(~root & np.isin(w.s[w.me], RESIDENCE))      # 根以外指向家庭類者：到機構工作，或到營業家庭工作、受照顧或消費
    assert all(w.t[w.me[m]] != NONE or (w.r[w.mi[m]] == CG and w.s[w.me[m]] in (LTC, JAIL)) for m in other)
    boarder = np.unique(w.mi[w.s[w.me] == DORM])
    assert len(boarder) > 10 and (w.r[boarder] == ST).all() and not np.isin(boarder, w.mi[root & (w.s[w.me] == HOME)]).any()
    assert resident_count(w)[w.s == HOME].sum() + len(boarder) + (w.r == IN).sum() == w.N


@pytest.fixture(scope="module")
def town():
    return generate(P, 10000, 1)[0]


def test_home_businesses(town):
    """R-40至R-43、A-18：三種營業家庭都存在，各有一名只以自家為固定分身點的經營者；一般家庭沒有任何外人。"""
    w, m = town, resident_count(town)
    n = {b: int((w.t == b).sum()) for b in (SITTER, DEPT)}
    assert n[SITTER] > 5 and n[DEPT] == 80 and int((w.t >= OPEN[0]).sum()) == 50
    owner = np.flatnonzero(w.r == OW)
    assert len(owner) == (w.t != NONE).sum() and (np.bincount(w.mi[w.ml <= 2], minlength=w.N)[owner] == 1).all()
    plain = (w.s == HOME) & (w.t == NONE)
    assert (place_count(w)[plain] == m[plain]).all() and (w.C[plain] == m[plain]).all()


def test_staff_and_customers_live_elsewhere(town):
    """R-41：在他人家中的員工、受托幼兒與顧客，其根分身點都在別處。"""
    w = town
    root = np.empty(w.N, int)
    root[w.mi[w.ml == 0]] = w.me[w.ml == 0]
    guest = (w.t[w.me] != NONE) & (w.ml > 0)
    assert guest.sum() > 500 and (root[w.mi[guest]] != w.me[guest]).all()
    at = w.t[w.me] == SITTER
    assert (w.r[w.mi[at & (w.ml > 0)]] == NU).all() and (w.ml[at & (w.ml > 0)] == 1).all()


def test_home_shops_are_taken_from_the_census_total(town):
    """R-44、T-17：開放場所的總數不因家庭商店而增加。"""
    w = town
    op = public_type(w) >= OPEN[0]
    assert op.sum() == 250 and (public_count(w) <= public_capacity(w)).all() and public_capacity(w)[op].min() >= P.c_min


def test_shop_becomes_a_plain_home_in_lockdown(town):
    lock = lockdown(town)
    assert (place_count(lock)[lock.t != NONE] == resident_count(town)[town.t != NONE]).all()


def test_without_home_business_nobody_visits_homes():
    w, _ = generate(replace(P, home_shop_p=0, studio_pc=0, sitter_p=0), 3000, 2)
    assert (w.t == NONE).all() and not (w.r == OW).any() and (w.ml[w.s[w.me] == HOME] == 0).all()
