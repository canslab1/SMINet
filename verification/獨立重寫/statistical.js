'use strict';
/*
 * Re-implementation from article.md alone (blind reproduction test).
 * node model.js                 -> baseline, 40 networks, writes results.json
 * node model.js variants        -> one-at-a-time alternative readings, writes variants.json
 * Every "ASSUME n" comment marks a place where the article is silent or ambiguous.
 */
const fs = require('fs');
const path = require('path');

/* ---------- PRNG: sfc32 seeded by splitmix32 ---------- */
function makeRng(seed) {
  let s = (seed ^ 0x9e3779b9) >>> 0;
  const sm = () => {
    s = (s + 0x9e3779b9) >>> 0;
    let t = s ^ (s >>> 16); t = Math.imul(t, 0x21f0aaad);
    t ^= t >>> 15; t = Math.imul(t, 0x735a2d97);
    return (t ^ (t >>> 15)) >>> 0;
  };
  let a = sm(), b = sm(), c = sm(), d = 1;
  const u32 = () => {
    const t = (((a + b) >>> 0) + d) >>> 0;
    d = (d + 1) >>> 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) >>> 0;
    c = ((c << 21) | (c >>> 11)) >>> 0;
    c = (c + t) >>> 0;
    return t;
  };
  for (let i = 0; i < 20; i++) u32();
  const R = {
    u: () => (u32() * 2097152 + (u32() >>> 11)) / 9007199254740992,
    int: (n) => Math.floor(R.u() * n),
    bern: (p) => R.u() < p,
    shuffle: (arr) => {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = R.int(i + 1); const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
      }
      return arr;
    },
    cum: (w) => { let s2 = 0; return w.map((x) => (s2 += x)); },
    pick: (cum) => {
      const x = R.u() * cum[cum.length - 1];
      let lo = 0, hi = cum.length - 1;
      while (lo < hi) { const m = (lo + hi) >> 1; if (x < cum[m]) hi = m; else lo = m + 1; }
      return lo;
    },
  };
  return R;
}

/* ---------- Tables ---------- */
const POP = [833.8, 1203.0, 569.0, 968.6, 1094.4, 1442.3, 1562.0, 1563.0, 1887.6, 2003.2, 1737.5, 1774.0, 1768.9, 4806.1];
const EDU = [66.6, 100, 100, 90.4, 50.5, 6.1, 0, 0, 0, 0, 0, 0, 0, 0];
const EMP = [0, 0, 0, 89.1, 87.6, 93.1, 89.1, 90.1, 87.4, 83.3, 78.6, 62.7, 43.5, 10.5];
const COR = [0, 0, 0, 0, 0.60, 0.60, 0.46, 0.46, 0.43, 0.43, 0.30, 0.30, 0.19, 0.06];
const G15 = 3, G20 = 4, G25 = 5, G60 = 12, G65 = 13; // age-group indices
const HH = [15.62, 33.55, 23.68, 17.08, 6.12, 2.76, 0.81, 0.24, 0.14];
const CLASS_SIZE = [20, 23, 26.3, 31.2, 40]; // kindergarten, primary, junior, senior, college
const CRAM = [0, 0.53, 0.429, 0.196, 0];
const T = { REST: 0, SHOP: 1, CLIN: 2, BAR: 3, CLUB: 4, BUS: 5, MUS: 6, GYM: 7, SKATE: 8, CINE: 9, MALL: 10 };
const TYPES = [
  [30, 10, 400], [30, 10, 200], [10, 10, 120], [5, 10, 160], [5, 10, 120], [5, 40, 120],
  [2, 100, 1000], [4, 100, 1000], [1, 100, 600], [2, 100, 600], [4, 200, 1000]];
const DEPT_W = []; for (let s = 1; s <= 29; s++) DEPT_W.push(s === 1 ? 49.75 : s <= 9 ? 4.11 : 0.868);

const ROLE = ['居家幼兒', '送托幼兒', '學生<15', '學生15+', '上班族無職位', '上班族有職位', '業務員',
  '獨居老人', '同住長者', '日照長者', '教師', '照顧人員', '自家經營者', '居家成人', '機構住民'];
const R_ = { HOMEKID: 0, CAREKID: 1, STU: 2, STU15: 3, OFF0: 4, OFF: 5, SALES: 6, ALONE: 7, ELDER: 8, DAYC: 9, TEACH: 10, CARER: 11, OWNER: 12, HOMEADULT: 13, INST: 14 };
const OUT = [54.5, 100, 100, 80, 86.3, 86.3, 86.3, 55.4, 55.4, 100, 100, 100, 51.7, 51.7, 0];

/* ---------- Generator ---------- */
function generate(N, seed, opt = {}) {
  const R = makeRng(seed);
  const grp = new Uint8Array(N);
  const cumPop = R.cum(POP);
  if (opt.ageQuota) { // variant: ages in exact proportion
    const a = []; const tot = cumPop[13]; for (let i = 0; i < N; i++) { const x = (i + 0.5) / N * tot; let k = 0; while (cumPop[k] <= x) k++; a.push(k); }
    R.shuffle(a).forEach((k, i) => (grp[i] = k));
  } else for (let i = 0; i < N; i++) grp[i] = R.pick(cumPop);

  // Places. kind: 0 household 1 dorm 2 LTC 3 prison 4 class 5 cram 6 nursery 7 daycare 8 open venue 9 department
  const pKind = [], pMem = [];
  const newPlace = (k) => { pKind.push(k); pMem.push([]); return pKind.length - 1; };
  const home = new Int32Array(N).fill(-1);
  const fixed = Array.from({ length: N }, () => []); // fixed places other than home
  const cap1 = (n, avg) => Math.ceil(n / avg - 1e-9);

  // step 1: institutions. ASSUME 1: independent Bernoulli per person; the two are exclusive.
  const inst = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    const u = R.u() * 100;
    if (u < COR[grp[i]]) inst[i] = 2;
    else if (grp[i] === G65 && u < COR[grp[i]] + 2.05) inst[i] = 1;
  }
  // step 2: students (ASSUME 2: schooling rate applied to non-residents of institutions)
  const lev = new Int8Array(N).fill(-1);
  const dorm = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    if (inst[i]) continue;
    const g = grp[i];
    if (!R.bern(EDU[g] / 100)) continue;
    lev[i] = g === 0 ? 0 : g === 1 ? 1 : g === 2 ? 2 : g === 3 ? (R.bern(0.363) ? 4 : 3) : 4;
    if (lev[i] === 4 && R.bern(0.467)) dorm[i] = 1;
  }
  const employed = new Uint8Array(N);
  for (let i = 0; i < N; i++) if (!inst[i] && lev[i] < 0 && R.bern(EMP[grp[i]] / 100)) employed[i] = 1;

  // units: ceil(n/avg), members spread evenly (sizes differ by at most one), random order
  function units(members, avg, kind, asHome) {
    const n = members.length; if (!n) return [];
    const m = cap1(n, avg); const ids = [];
    for (let k = 0; k < m; k++) ids.push(newPlace(kind));
    R.shuffle(members);
    members.forEach((p, k) => { const v = ids[k % m]; if (asHome) home[p] = v; else fixed[p].push(v); });
    return ids;
  }
  const all = Array.from({ length: N }, (_, i) => i);
  const careUnits = [];
  units(all.filter((i) => dorm[i]), 4, 1, true);
  careUnits.push(...units(all.filter((i) => inst[i] === 1), 6, 2, true));
  careUnits.push(...units(all.filter((i) => inst[i] === 2), 10, 3, true));

  // step 3: households
  const civ = all.filter((i) => home[i] < 0);
  const cumHH = R.cum(HH);
  const sizes = []; let seats = 0;
  let deck = [];
  if (opt.hhQuota) { // variant: household sizes in exact proportion instead of independent draws
    const n = Math.ceil(civ.length / HH.reduce((t, w, k) => t + w * (k + 1) / 100, 0)) + 20;
    HH.forEach((w, k) => { for (let q = 0; q < Math.round(w * n / 100); q++) deck.push(k + 1); });
    R.shuffle(deck);
  }
  while (seats < civ.length) { const s = deck.length ? deck.pop() : R.pick(cumHH) + 1; sizes.push(s); seats += s; }
  sizes[sizes.length - 1] -= seats - civ.length;
  const hhId = sizes.map(() => newPlace(0));
  const nHH = sizes.length;
  const singles = [], multis = [];
  sizes.forEach((s, k) => (s === 1 ? singles : multis).push(k));
  // singles: 65+ first. ASSUME 3: "15.6% of all 65+" counts institutional elders in the base; capped by the number of single households.
  const elders = R.shuffle(civ.filter((i) => grp[i] === G65));
  const nOldAll = all.filter((i) => grp[i] === G65).length;
  let nAlone = Math.min(Math.round(0.156 * nOldAll), singles.length, elders.length);
  R.shuffle(singles);
  const used = new Uint8Array(N);
  const alone = new Uint8Array(N);
  let e = 0;
  const mids = R.shuffle(civ.filter((i) => grp[i] >= G20 && grp[i] <= G60));
  let mi = 0;
  singles.forEach((k, idx) => {
    const p = idx < nAlone ? elders[e++] : mids[mi++];
    home[p] = hhId[k]; used[p] = 1; alone[p] = 1;
  });
  const adults = R.shuffle(civ.filter((i) => !used[i] && grp[i] >= G20));
  let ai = 0; const seatsLeft = [];
  multis.forEach((k) => {
    const p = adults[ai++]; home[p] = hhId[k]; used[p] = 1;
    for (let s = 1; s < sizes[k]; s++) seatsLeft.push(k);
  });
  const rest = R.shuffle(civ.filter((i) => !used[i]));
  rest.forEach((p, j) => { home[p] = hhId[seatsLeft[j]]; });

  // step 4: classes, cram schools, child care, day care
  const role = new Int8Array(N).fill(-1);
  const classes = [];
  for (let L = 0; L < 5; L++) classes.push(...units(all.filter((i) => lev[i] === L), CLASS_SIZE[L], 4, false));
  for (let L = 1; L <= 3; L++) {
    careUnits.push(...units(all.filter((i) => lev[i] === L && R.bern(CRAM[L])), 15, 5, false));
  }
  const nurseryKids = [], nannyKids = [];
  for (let i = 0; i < N; i++) if (grp[i] === 0 && lev[i] < 0) {
    const u = R.u();
    if (u < 0.141) nurseryKids.push(i); else if (u < 0.141 + 0.103) nannyKids.push(i);
  }
  careUnits.push(...units(nurseryKids, 5, 6, false));
  const dayc = [];
  for (let i = 0; i < N; i++) if (grp[i] === G65 && !inst[i] && !employed[i] && !alone[i] && R.bern(0.0118)) dayc.push(i);
  careUnits.push(...units(dayc, 8, 7, false));

  // teachers and carers. ASSUME 4: carers come from the same pool (employed, 25-64)
  const carerMin = opt.carer20 ? G20 : G25, carerMax = opt.carer20 ? G65 : G60;
  const tpool = R.shuffle(all.filter((i) => employed[i] && grp[i] >= G25 && grp[i] <= G60));
  let ti = 0;
  const teachers = [];
  for (const v of classes) { const p = tpool[ti++]; role[p] = R_.TEACH; fixed[p].push(v); teachers.push(p); }
  const cpool = R.shuffle(all.filter((i) => employed[i] && role[i] < 0 && grp[i] >= carerMin && grp[i] <= carerMax));
  careUnits.forEach((v, k) => { const p = cpool[k]; role[p] = R_.CARER; fixed[p].push(v); });

  // step 5: open venues. capacity integer in [10,1000], P ~ c^-2
  const nOpen = Math.round(0.025 * N);
  const capW = []; for (let c = 10; c <= 1000; c++) capW.push(1 / (c * c));
  const cumCap = R.cum(capW);
  // job-bearing units: {type(-1 = department), cap, jobs, place}
  const biz = [];
  for (let k = 0; k < nOpen; k++) {
    const c = opt.contCap ? Math.floor(1 / (0.1 - R.u() * (0.1 - 0.001))) : 10 + R.pick(cumCap);
    const w = TYPES.map((t) => (c >= t[1] && c <= t[2] ? t[0] : 0));
    biz.push({ type: R.pick(R.cum(w)), cap: c, jobs: Math.min(29, Math.ceil(c * 0.05 - 1e-9)), place: -1, owner: -1 });
  }

  // step 6: home operators
  const ownerHH = new Set();
  const nannyKidHH = new Set(nannyKids.map((i) => home[i]));
  const pool6 = R.shuffle(all.filter((i) => employed[i] && role[i] < 0 && grp[i] >= G20));
  const takeOwner = (ok) => {
    for (let k = 0; k < pool6.length; k++) {
      const p = pool6[k];
      if (role[p] >= 0 || ownerHH.has(home[p]) || !ok(p)) continue;
      role[p] = R_.OWNER; ownerHH.add(home[p]); return p;
    }
    throw new Error('no owner');
  };
  // nannies: ceil(n/1.03) units, each merged with the nanny's household
  const nNanny = nannyKids.length ? cap1(nannyKids.length, 1.03) : 0;
  const nannyHomes = [];
  for (let k = 0; k < nNanny; k++) nannyHomes.push(home[takeOwner((p) => !nannyKidHH.has(home[p]))]);
  if (opt.nannySeparate) { // variant
    const nannies = all.filter((i) => role[i] === R_.OWNER);
    for (let k = 0; k < nNanny; k++) { nannyHomes[k] = newPlace(6); fixed[nannies[k]].push(nannyHomes[k]); }
  }
  R.shuffle(nannyKids).forEach((p, k) => fixed[p].push(nannyHomes[k % nNanny]));
  const shopOwners = [], studioOwners = [];
  const nShop = Math.round(0.2 * nOpen), nStudio = Math.round(0.008 * N);
  for (let k = 0; k < nShop; k++) shopOwners.push(takeOwner(() => true));
  for (let k = 0; k < nStudio; k++) studioOwners.push(takeOwner(() => true));
  const elig = R.shuffle(biz.filter((b) => b.jobs <= 4 && b.type <= T.CLIN));
  if (elig.length < nShop) throw new Error('too few small shops');
  shopOwners.forEach((p, k) => { const b = elig[k]; b.owner = p; b.place = home[p]; });

  // step 7: remaining employed
  const first = [], second = [];
  for (let i = 0; i < N; i++) {
    if (!employed[i] || role[i] >= 0) continue;
    if (R.bern(0.05)) { role[i] = R_.SALES; first.push(i); continue; }
    const k = R.pick([7.66, 92.35, 100.01]);
    role[i] = k === 0 ? R_.OFF0 : R_.OFF;
    if (k >= 1) first.push(i);
    if (k === 2) second.push(i);
  }
  const partTeach = teachers.filter(() => R.bern(0.917));
  // departments: generated one by one until the three conditions hold
  // ASSUME 5: "needed by studios" = one position per studio; total demand includes the owners' own positions.
  const openJobs = biz.reduce((s, b) => s + b.jobs, 0);
  const demDept = partTeach.length + nStudio * (opt.studioFull ? 2 : 1), demAll = demDept + first.length + second.length + nShop - (opt.ownersNotInDemand ? nShop + nStudio : 0);
  const cumDept = R.cum(DEPT_W);
  let dJobs = 0, dSmall = 0; const depts = [];
  while (!(dJobs >= demDept + 33 && dJobs + openJobs >= demAll + 33 && dSmall >= nStudio)) {
    const s = R.pick(cumDept) + 1;
    depts.push({ type: -1, cap: s + 4, jobs: s, place: -1, owner: -1 });
    dJobs += s; if (s <= 4) dSmall++;
  }
  const small = R.shuffle(depts.filter((b) => b.jobs <= 4));
  studioOwners.forEach((p, k) => { small[k].owner = p; small[k].place = home[p]; });
  biz.push(...depts);
  for (const b of biz) if (b.place < 0) b.place = newPlace(b.type < 0 ? 9 : 8);

  // job assignment: probability proportional to remaining positions = uniform draw from list of free slots
  const rem = biz.map((b) => b.jobs - (b.owner >= 0 ? 1 : 0));
  function assign(list, deptOnly) {
    const slots = [];
    biz.forEach((b, k) => { if (!deptOnly || b.type < 0) for (let s = 0; s < rem[k]; s++) slots.push(k); });
    for (const p of list) {
      let j, k, tries = 0;
      do {
        j = R.int(slots.length); k = slots[j];
        if (++tries > 100000) throw new Error('job dead end');
      } while (biz[k].place === home[p] || fixed[p].includes(biz[k].place));
      slots[j] = slots[slots.length - 1]; slots.pop(); rem[k]--;
      fixed[p].push(biz[k].place);
    }
  }
  assign(R.shuffle(partTeach), true);
  if (opt.salesDept) { assign(R.shuffle(first.filter((i) => role[i] === R_.SALES)), true); assign(R.shuffle(first.filter((i) => role[i] !== R_.SALES)), false); }
  else assign(R.shuffle(first), false);
  assign(R.shuffle(second), false);

  // remaining roles
  const isNurs = new Uint8Array(N); nurseryKids.forEach((i) => (isNurs[i] = 1)); nannyKids.forEach((i) => (isNurs[i] = 1));
  const isDay = new Uint8Array(N); dayc.forEach((i) => (isDay[i] = 1));
  for (let i = 0; i < N; i++) {
    if (role[i] >= 0) continue;
    if (inst[i]) role[i] = R_.INST;
    else if (lev[i] >= 0) role[i] = grp[i] >= G15 ? R_.STU15 : R_.STU;
    else if (grp[i] === 0) role[i] = isNurs[i] ? R_.CAREKID : R_.HOMEKID;
    else if (grp[i] === G65) role[i] = alone[i] ? R_.ALONE : isDay[i] ? R_.DAYC : R_.ELDER;
    else role[i] = R_.HOMEADULT;
  }

  // step 8: going out
  const out = new Uint8Array(N);
  const z = new Int32Array(N);
  const LIMIT = (i) => {
    const F = fixed[i].length;
    switch (role[i]) {
      case R_.HOMEKID: case R_.CAREKID: return 3;
      case R_.STU: case R_.STU15: return F >= 2 ? 7 : 8;
      case R_.OFF0: return 15;
      case R_.OFF: case R_.TEACH: return F >= 2 ? 13 : 14;
      case R_.SALES: return 34;
      case R_.ALONE: return 7; case R_.ELDER: return 9; case R_.DAYC: return 4;
      case R_.CARER: case R_.OWNER: return 14;
      case R_.HOMEADULT: return 12;
    }
  };
  const visits = [];
  for (let i = 0; i < N; i++) {
    if (!R.bern(OUT[role[i]] / 100)) continue;
    out[i] = 1;
    const F = fixed[i].length, lo = Math.max(1, F), hi = F + LIMIT(i), a = role[i] === R_.SALES ? 1.5 : 2.5;
    const w = []; for (let q = lo; q <= hi; q++) w.push(Math.pow(q, -a));
    z[i] = lo + R.pick(R.cum(w));
    for (let q = F; q < z[i]; q++) visits.push(i);
  }
  if (!opt.sequential) R.shuffle(visits);
  // occupancy at each business: ASSUME 6: only staff who go out that day count; the owner always counts.
  const bizAt = new Map(); biz.forEach((b, k) => bizAt.set(b.place, k));
  const occ = new Int32Array(biz.length);
  biz.forEach((b, k) => { if (b.owner >= 0) occ[k] = 1; });
  if (opt.visitorsOnly) occ.fill(0); // variant: neither attraction nor capacity counts staff
  else for (let i = 0; i < N; i++) if (out[i] || opt.absentCount) for (const v of fixed[i]) if (bizAt.has(v)) occ[bizAt.get(v)]++;
  if (opt.staffFree) biz.forEach((b, k) => { b.cap += occ[k]; }); // variant: capacity for visitors only
  const random = Array.from({ length: N }, () => []);
  let failed = 0;
  const cum = new Float64Array(biz.length);
  for (const p of visits) {
    const r = role[p], n = r === R_.SALES ? biz.length : nOpen;
    const student = r === R_.STU || r === R_.STU15;
    const young = r === R_.HOMEKID || r === R_.CAREKID;
    const old = r === R_.ALONE || r === R_.ELDER || r === R_.DAYC;
    let s = 0;
    for (let k = 0; k < n; k++) {
      const b = biz[k]; let w = 0;
      if (occ[k] < b.cap && !(opt.closeIfOut && b.owner >= 0 && out[b.owner]) && b.place !== home[p] && !fixed[p].includes(b.place) && !random[p].includes(b.place) &&
        !(b.type === T.BAR && (student || young || old)) && !(b.type === T.SKATE && old) && !(b.type === T.CLUB && !student) &&
        !(opt.noStudioVisit && b.type < 0 && b.owner >= 0)) w = opt.uniform ? 1 : occ[k] + 1;
      s += w; cum[k] = s;
    }
    if (s === 0) { failed++; continue; }
    const x = R.u() * s; let k = 0; while (cum[k] <= x) k++;
    occ[k]++; random[p].push(biz[k].place);
  }
  return { N, grp, role, inst, home, fixed, random, out, biz, occ, nOpen, failed, nVisits: visits.length, nPlaces: pKind.length, pKind, nHH, opt };
}

/* ---------- Measures ---------- */
function measure(g, R, heavy) {
  const { N, home, fixed, random, out, role, grp } = g;
  const P = g.nPlaces;
  // members present that day; code f=1 fixed, 0 random
  const mem = Array.from({ length: P }, () => []), memF = Array.from({ length: P }, () => []);
  let nf = 0, nr = 0, nfAll = 0;
  for (let i = 0; i < N; i++) {
    mem[home[i]].push(i); memF[home[i]].push(i); nf++; nfAll += 1 + fixed[i].length;
    if (out[i]) for (const v of fixed[i]) { mem[v].push(i); memF[v].push(i); nf++; }
    for (const v of random[i]) { mem[v].push(i); nr++; }
  }
  const stamp = new Int32Array(N).fill(-1);
  const deg = new Int32Array(N), cdeg = new Int32Array(N), ldeg = new Int32Array(N);
  const hs = new Int32Array(P); for (let i = 0; i < N; i++) hs[home[i]]++;
  const placesOf = (i) => [home[i], ...(out[i] ? fixed[i] : []), ...random[i]];
  const nb = heavy ? new Array(N) : null;
  let tag = 0;
  for (let i = 0; i < N; i++) {
    tag++; stamp[i] = tag; let d = 0; const list = heavy ? [] : null;
    for (const v of placesOf(i)) for (const j of mem[v]) if (stamp[j] !== tag && !(g.opt.noFamily && g.pKind[v] === 0 && home[i] !== home[j] && ((home[j] === v && role[j] !== R_.OWNER) || (home[i] === v && role[i] !== R_.OWNER)))) { stamp[j] = tag; d++; if (heavy) list.push(j); }
    deg[i] = d; if (heavy) nb[i] = Int32Array.from(list);
    tag++; stamp[i] = tag; d = 0;
    for (const v of [home[i], ...(out[i] ? fixed[i] : [])]) for (const j of memF[v]) if (stamp[j] !== tag && !(g.opt.noFamily && g.pKind[v] === 0 && home[i] !== home[j] && ((home[j] === v && role[j] !== R_.OWNER) || (home[i] === v && role[i] !== R_.OWNER)))) { stamp[j] = tag; d++; }
    cdeg[i] = d; ldeg[i] = hs[home[i]] - 1;
  }
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
  const median = (a) => { const b = Array.from(a).sort((x, y) => x - y), n = b.length; return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2; };
  // survey rows
  const c = [0, 0, 0, 0, 0]; let base = 0;
  for (let i = 0; i < N; i++) if (grp[i] >= G15 && !g.inst[i]) {
    base++; const n = out[i] ? fixed[i].length + random[i].length : 0; c[Math.min(4, n)]++;
  }
  // components via union-find
  const par = Int32Array.from({ length: N }, (_, i) => i);
  const find = (x) => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
  for (const m of mem) for (let k = 1; k < m.length; k++) { const a = find(m[0]), b = find(m[k]); if (a !== b) par[a] = b; }
  const sz = new Int32Array(N); for (let i = 0; i < N; i++) sz[find(i)]++;
  let top = 0; for (let i = 0; i < N; i++) if (sz[i] > sz[top]) top = i;
  const res = {
    out0: 100 * c[0] / base, out1: 100 * c[1] / base, out2p: 100 * (c[2] + c[3] + c[4]) / base,
    out2: 100 * c[2] / base, out3: 100 * c[3] / base, out4p: 100 * c[4] / base,
    fixedPer: nf / N, randomPer: nr / N, fixedPerAll: nfAll / N, places: P,
    contacts: mean(deg), contactsMedian: median(deg), close: mean(cdeg), lockdown: mean(ldeg),
    giant: 100 * sz[top] / N, failedVisits: g.failed, visits: g.nVisits,
    maxContacts: Math.max(...deg), households: g.nHH, departments: g.biz.length - g.nOpen,
  };
  let full = 0; for (let k = 0; k < g.nOpen; k++) if (g.occ[k] >= g.biz[k].cap) full++;
  res.openFull = 100 * full / g.nOpen;
  let fullD = 0; for (let k = g.nOpen; k < g.biz.length; k++) if (g.occ[k] >= g.biz[k].cap) fullD++;
  res.deptFull = 100 * fullD / (g.biz.length - g.nOpen);
  ROLE.forEach((name, r) => {
    const d = []; for (let i = 0; i < N; i++) if (role[i] === r) d.push(deg[i]);
    res['share:' + name] = 100 * d.length / N; res['median:' + name] = d.length ? median(d) : NaN;
  });
  if (heavy) {
    const smp = R.shuffle(Array.from({ length: N }, (_, i) => i)).slice(0, 400);
    let s0 = 0, n2 = 0;
    for (const i of smp) {
      const k = nb[i].length; if (k < 2) continue;
      tag++; for (const j of nb[i]) stamp[j] = tag;
      let e = 0; for (const j of nb[i]) for (const q of nb[j]) if (stamp[q] === tag) e++;
      s0 += e / (k * (k - 1)); n2++;
    }
    res.clustering = s0 / smp.length; res.clusteringDeg2 = s0 / n2;
    const lcc = R.shuffle(Array.from({ length: N }, (_, i) => i).filter((i) => find(i) === top)).slice(0, 60);
    let ds = 0, dn = 0; const dist = new Int32Array(N);
    for (const src of lcc) {
      dist.fill(-1); dist[src] = 0; let fr = [src];
      while (fr.length) { const nx = []; for (const a of fr) for (const b of nb[a]) if (dist[b] < 0) { dist[b] = dist[a] + 1; ds += dist[b]; dn++; nx.push(b); } fr = nx; }
    }
    res.pathLength = ds / dn;
  }
  return res;
}

/* ---------- Consistency checks on one network ---------- */
function check(g) {
  const bad = [];
  const adult = new Uint8Array(g.nPlaces), cnt = new Int32Array(g.nPlaces);
  for (let i = 0; i < g.N; i++) {
    cnt[g.home[i]]++; if (g.grp[i] >= G20) adult[g.home[i]] = 1;
    const s = [g.home[i], ...g.fixed[i], ...g.random[i]];
    if (new Set(s).size !== s.length) bad.push('duplicate place for person ' + i);
    if (!g.out[i] && g.random[i].length) bad.push('visits without going out');
  }
  for (let v = 0; v < g.nPlaces; v++) if (g.pKind[v] === 0 && (!adult[v] || !cnt[v])) bad.push('household without adult ' + v);
  g.biz.forEach((b, k) => { if (g.occ[k] > b.cap) bad.push('over capacity ' + k); });
  return bad;
}

function run(N, seeds, heavyN, opt) {
  const rows = [];
  for (const s of seeds) {
    const g = generate(N, s, opt);
    const bad = check(g); if (bad.length) throw new Error('seed ' + s + ': ' + bad.slice(0, 3).join('; '));
    rows.push(measure(g, makeRng(1000003 + s), rows.length < heavyN));
  }
  const sum = {};
  for (const k of Object.keys(rows[0])) {
    const v = rows.map((r) => r[k]).filter((x) => x !== undefined && !Number.isNaN(x));
    const m = v.reduce((a, b) => a + b, 0) / v.length;
    sum[k] = { mean: m, sd: Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, v.length - 1)), n: v.length, min: Math.min(...v), max: Math.max(...v) };
  }
  return { sum, rows };
}

module.exports = { generate, measure, check, run, makeRng };

if (require.main === module) {
  const seeds = Array.from({ length: 40 }, (_, i) => i);
  if (process.argv[2] === 'variants') {
    const V = { base: {}, carer20: { carer20: true }, absentCount: { absentCount: true }, staffFree: { staffFree: true }, noStudioVisit: { noStudioVisit: true }, uniform: { uniform: true }, nannySeparate: { nannySeparate: true },
      contCap: { contCap: true }, studioFull: { studioFull: true }, sequential: { sequential: true }, closeIfOut: { closeIfOut: true }, salesDept: { salesDept: true }, noFamily: { noFamily: true }, visitorsOnly: { visitorsOnly: true }, ownersNotInDemand: { ownersNotInDemand: true } };
    const seeds = Array.from({ length: 200 }, (_, i) => 1000 + i);
    const o = {};
    for (const [k, opt] of Object.entries(V)) { o[k] = run(10000, seeds, 20, opt).sum; console.log(k, 'done'); }
    fs.writeFileSync(path.join(__dirname, 'variants.json'), JSON.stringify(o, null, 1));
  } else {
    const t = Date.now();
    const { sum, rows } = run(10000, seeds, 10, {});
    fs.writeFileSync(path.join(__dirname, 'results.json'), JSON.stringify({ N: 10000, seeds: seeds.length, heavyNetworks: 10, summary: sum, perNetwork: rows }, null, 1));
    for (const [k, v] of Object.entries(sum)) console.log(k.padEnd(22), v.mean.toFixed(3).padStart(10), '±', v.sd.toFixed(3).padStart(8), `n=${v.n} [${v.min.toFixed(2)}, ${v.max.toFixed(2)}]`);
    console.log('seconds', (Date.now() - t) / 1000);
  }
}
