"""
Zgjidhësi: Iterated Local Search (ILS) me zëvendësim të anijeve ("ruin & recreate").

Problemi: zgjidh bashkësinë më të vogël të anijeve (orbitë + fazë) ashtu që gabimi
(MSE) të jetë <= 0.05. Greedy i pastër ngec, sepse çdo anije shton edhe kuti të rreme
(përsëritjet periodike jashtë shkronjave) që nuk mund të hiqen më. Prandaj:

1. Ndërtim fillestar greedy (shto anijen që e ul më shumë gabimin).
2. Zbritje koordinative: për çdo anije, hiqe dhe ri-vendose në kandidatin më të mirë
   (të vlerësuar për të gjithë kandidatët me prefiks-shuma, O(1) për kuti).
3. Kur zgjidhja është e vlefshme, hiq anijen më pak të dobishme (K -> K-1) dhe vazhdo.
4. Kur ngec, bëj "shkundje" (hiq r anije të rastësishme, ri-vendosi) dhe pranoje
   vetëm nëse gabimi nuk keqësohet. Nëse ngec shumë, kthehu te zgjidhja më e mirë e vlefshme.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .model import FastModel


@dataclass
class State:
    model: FastModel
    cnt: np.ndarray = None
    ships: list = field(default_factory=list)  # [orb, ph, mask]
    orb_count: np.ndarray = None

    def __post_init__(self):
        if self.cnt is None:
            self.cnt = np.zeros(self.model.T, dtype=np.int16)
        if self.orb_count is None:
            self.orb_count = np.zeros(self.model.n_orbits, dtype=np.int32)

    @property
    def K(self):
        return len(self.ships)

    def err(self):
        return self.model.error(self.cnt)

    def full_mask(self):
        return (self.orb_count >= self.model.max_per_orbit).astype(np.int32) if np.any(
            self.orb_count >= self.model.max_per_orbit) else None

    def add(self, orb, ph, mask=None):
        mask = self.model.mask_counts(orb, ph) if mask is None else mask
        self.cnt += mask
        self.ships.append([orb, ph, mask])
        self.orb_count[orb] += 1

    def pop(self, i):
        orb, ph, mask = self.ships.pop(i)
        self.cnt -= mask
        self.orb_count[orb] -= 1
        return orb, ph, mask

    def snapshot(self):
        return self.cnt.copy(), [list(s) for s in self.ships], self.orb_count.copy()

    def restore(self, snap):
        self.cnt = snap[0].copy()
        self.ships = [list(s) for s in snap[1]]
        self.orb_count = snap[2].copy()

    def pairs(self):
        return [(s[0], s[1]) for s in self.ships]


def best_insert(st, rng, frac):
    Wc = st.model.prefix_weights(st.cnt)
    return st.model.best_rows(Wc, st.full_mask(), rng, frac)


def descend(st, rng, frac, deadline, max_passes=20):
    """Zbritje koordinative: ri-vendos çdo anije në kandidatin më të mirë; monoton në gabim."""
    m = st.model
    for _ in range(max_passes):
        improved = False
        for i in rng.permutation(st.K):
            if time.time() > deadline:
                return
            e_old = st.err()
            orb, ph, mask = st.pop(int(i))
            cost, cand = best_insert(st, rng, frac)
            new_mask = m.mask_counts(*cand)
            e_new = m.error(st.cnt + new_mask)
            if e_new < e_old or (e_new == e_old and rng.random() < 0.3 and cand != (orb, ph)):
                st.add(cand[0], cand[1], new_mask)
                improved |= e_new < e_old
            else:
                st.add(orb, ph, mask)
        if not improved:
            return


def least_harmful(st):
    errs = [st.model.error(st.cnt - s[2]) for s in st.ships]
    return int(np.argmin(errs)), min(errs)


def kick(st, rng, frac, r):
    removed = 0
    for _ in range(min(r, st.K)):
        st.pop(int(rng.integers(st.K)))
        removed += 1
    for _ in range(removed):
        _, cand = best_insert(st, rng, frac)
        st.add(*cand)


def optimize(model, time_budget=300.0, seed=0, frac=0.35, stall_limit=40, verbose=True):
    """Kthen (ships, info). `ships` = listë (orb, ph) e zgjidhjes më të mirë të vlefshme."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    deadline = t0 + time_budget
    limit = model.limit
    log = (lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)) if verbose else (lambda *a: None)

    st = State(model)
    # 1) greedy fillestar
    while True:
        cost, cand = best_insert(st, rng, 1.0)
        if cost >= 0:
            break
        st.add(*cand)
    log(f"greedy: K={st.K} gabim={st.err()} (kufiri {limit})")

    best = None  # (K, ships, err)
    stall, cur_err = 0, None
    history = []
    while time.time() < deadline:
        descend(st, rng, frac, deadline)
        e = st.err()
        if e <= limit:
            if best is None or st.K < best[0]:
                best = (st.K, st.pairs(), e)
                history.append((time.time() - t0, st.K, e))
                log(f"E VLEFSHME: K={st.K} gabim={e}")
            if st.K <= 1:
                break
            i, _ = least_harmful(st)
            st.pop(i)
            stall, cur_err = 0, None
            continue

        # i pavlefshëm: ILS me shkundje
        cur_err = e if cur_err is None else min(cur_err, e)
        snap = st.snapshot()
        base = st.err()
        while time.time() < deadline and stall < stall_limit:
            kick(st, rng, frac, int(rng.integers(1, 4)))
            descend(st, rng, frac, deadline, max_passes=3)
            e2 = st.err()
            if e2 <= limit:
                break
            if e2 < base:
                base, snap, stall = e2, st.snapshot(), 0
                if verbose and base < cur_err:
                    cur_err = base
                    log(f"  K={st.K} gabim -> {base}")
            else:
                st.restore(snap)
                stall += 1
        if st.err() <= limit:
            continue
        if stall >= stall_limit:
            stall = 0
            if best is None:  # asnjë zgjidhje e vlefshme akoma -> shto një anije
                st.restore(snap)
                _, cand = best_insert(st, rng, 1.0)
                st.add(*cand)
                log(f"shtoj anije: K={st.K}")
            else:  # riniso nga më e mira e vlefshme, hiq një anije të rastësishme
                st = State(model)
                for o, ph in best[1]:
                    st.add(o, ph)
                st.pop(int(rng.integers(st.K)))
                cur_err = None
                log(f"riniset nga K={best[0]}, provoj K={st.K}")

    info = {"seconds": time.time() - t0, "history": history,
            "feasible": best is not None}
    if best is None:
        return st.pairs(), {**info, "K": st.K, "err": st.err()}
    return best[1], {**info, "K": best[0], "err": best[2]}
