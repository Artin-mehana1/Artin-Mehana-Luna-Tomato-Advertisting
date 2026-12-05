"""
LNS me MILP (Large Neighbourhood Search): heq r anije nga një zgjidhje e vlefshme dhe zgjidh SAKTËSISHT
(me HiGHS përmes scipy.optimize.milp) problemin e mbetur: sa anije më pak se r mjaftojnë për të ruajtur gabimin <= kufirin.

Nënproblemi:
  U  = kampionet ON të pambuluar nga anijet që mbeten, FP0 = kampionet OFF të mbuluar prej tyre
  x_c ∈ {0,1} për çdo kandidat c, y_i ∈ [0,1] për çdo i ∈ U
  y_i <= Σ_{c ∋ i} x_c ;   |U| − Σ y_i + FP0 + Σ off_c·x_c <= kufiri ;   Σ_{c ∈ orbita o} x_c <= 5 − (anije që mbeten në o)
  minimizo Σ x_c, me Σ x_c <= r − 1 (kërkojmë përmirësim)
(off_c numëron vetëm kampionet OFF të pambuluar, dhe shumohet pa zbritur mbivendosjet mes kandidatëve: kufi konservator.)
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .solver import State


def _prefix(mask, T, W):
    pad = np.zeros(T + 2 * W, dtype=np.int32)
    pad[W: W + T] = mask
    return np.concatenate([[0], np.cumsum(pad)]).astype(np.int32)


def residual_candidates(m, cnt, min_on, max_off, top):
    """Kandidatët që mbulojnë të paktën `min_on` kampione ON të pambuluar me më së shumti `max_off` OFF të rinj."""
    cov = cnt > 0
    Pu = _prefix((~cov) & m.target, m.T, m.W)
    Po = _prefix((~cov) & (~m.target), m.T, m.W)
    found = []
    for gi, gr in enumerate(m.groups):
        on = (Pu[gr.b1] - Pu[gr.a1]).sum(1)
        off = (Po[gr.b1] - Po[gr.a1]).sum(1)
        if gr.a2 is not None:
            on = on + (Pu[gr.b2] - Pu[gr.a2]).sum(1)
            off = off + (Po[gr.b2] - Po[gr.a2]).sum(1)
        sel = np.nonzero((on >= min_on) & (off <= max_off))[0]
        if len(sel):
            found.append((np.full(len(sel), gi), sel, on[sel], off[sel]))
    if not found:
        return None
    gi, row, on, off = (np.concatenate(z) for z in zip(*found))
    if len(row) > top:
        keep = np.argsort(-(on - 3 * off), kind="stable")[:top]
        gi, row, on, off = gi[keep], row[keep], on[keep], off[keep]
    return gi, row, off


def solve_subproblem(m, st, removed_idx, time_limit, min_on=6, max_off=10, top=30000):
    """Hiq `removed_idx` nga `st` (në vend) dhe kthen listën e re të kandidatëve (orb, ph), ose None."""
    r = len(removed_idx)
    removed = [st.pop(i) for i in sorted(removed_idx, reverse=True)]
    snapshot = removed
    try:
        cnt0 = st.cnt.copy()
        cov0 = cnt0 > 0
        U = np.nonzero((~cov0) & m.target)[0]
        FP0 = int(np.count_nonzero(cov0 & ~m.target))
        cand = residual_candidates(m, cnt0, min_on, max_off, top)
        if cand is None or len(U) == 0:
            return None
        gi, row, off = cand
        n = len(row)
        posU = -np.ones(m.T, dtype=np.int64)
        posU[U] = np.arange(len(U))
        rr, cc = [], []
        orb = np.empty(n, dtype=np.int64)
        ph = np.empty(n)
        for g in np.unique(gi):
            sel = np.nonzero(gi == g)[0]
            gr = m.groups[g]
            orb[sel], ph[sel] = gr.orb[row[sel]], gr.ph[row[sel]]
            for a in (gr.a1, gr.a2):
                if a is None:
                    continue
                st_ = a[row[sel]] - m.W  # fillimet origjinale
                idx = st_[:, :, None] + np.arange(m.W)[None, None, :]
                col = np.broadcast_to(sel[:, None, None], idx.shape)
                ok = (idx >= 0) & (idx < m.T)
                idx, col = idx[ok], col[ok]
                p = posU[idx]
                ok2 = p >= 0
                rr.append(p[ok2])
                cc.append(col[ok2])
        A = sp.csr_matrix((np.ones(sum(len(x) for x in rr)), (np.concatenate(rr), np.concatenate(cc))),
                          shape=(len(U), n))
        A.sum_duplicates()
        A.data[:] = 1.0
        nU = len(U)
        M1 = sp.hstack([-A, sp.identity(nU)]).tocsr()  # y - A x <= 0
        M2 = sp.csr_matrix(np.concatenate([off, -np.ones(nU)])[None, :])  # Σ off x − Σ y <= limit − |U| − FP0
        rhs2 = m.limit - nU - FP0
        orbs = np.unique(orb)
        omap = {o: i for i, o in enumerate(orbs)}
        M3 = sp.csr_matrix((np.ones(n), ([omap[o] for o in orb], np.arange(n))), shape=(len(orbs), n))
        M3 = sp.hstack([M3, sp.csr_matrix((len(orbs), nU))]).tocsr()
        cap = np.array([m.max_per_orbit - st.orb_count[o] for o in orbs], dtype=float)
        M4 = sp.csr_matrix(np.concatenate([np.ones(n), np.zeros(nU)])[None, :])  # Σ x <= r − 1
        cons = [LinearConstraint(M1, -np.inf, 0), LinearConstraint(M2, -np.inf, rhs2),
                LinearConstraint(M3, -np.inf, cap), LinearConstraint(M4, -np.inf, r - 1)]
        res = milp(np.concatenate([np.ones(n), np.zeros(nU)]), constraints=cons,
                   integrality=np.concatenate([np.ones(n), np.zeros(nU)]), bounds=Bounds(0, 1),
                   options={"time_limit": time_limit, "disp": False})
        if res.x is None:
            return None
        chosen = np.nonzero(res.x[:n] > 0.5)[0]
        return [(int(orb[c]), float(ph[c])) for c in chosen]
    finally:
        for orb_, ph_, mask_ in reversed(snapshot):  # rikthe gjendjen (thirrësi vendos më pas)
            st.add(orb_, ph_, mask_)


def lns_improve(model, ships, time_budget=300.0, seed=0, r_range=(5, 9), sub_time=25.0, verbose=True):
    """Përmirëson një zgjidhje të vlefshme `ships` [(orb, ph)] me LNS-MILP. Kthen listën më të mirë."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    st = State(model)
    for o, ph in ships:
        st.add(o, ph)
    assert st.err() <= model.limit, "zgjidhja fillestare nuk është e vlefshme"
    log = (lambda *a: print(f"[LNS {time.time() - t0:6.1f}s]", *a, flush=True)) if verbose else (lambda *a: None)
    it = fails = 0
    while time.time() - t0 < time_budget:
        it += 1
        r = int(rng.integers(r_range[0], r_range[1] + 1))
        r = min(r, st.K)
        idx = [int(i) for i in rng.choice(st.K, size=r, replace=False)]
        before = st.pairs()
        new = solve_subproblem(model, st, idx, min(sub_time, time_budget - (time.time() - t0)))
        if new is not None and len(new) < r:
            rest = [s for i, s in enumerate(before) if i not in idx]
            cand = State(model)
            for o, ph in rest + new:
                cand.add(o, ph)
            if cand.err() <= model.limit:
                st = cand
                fails = 0
                log(f"K -> {st.K} (r={r}, iter {it}, gabim {st.err()})")
                continue
        fails += 1
        if verbose and it % 10 == 0:
            log(f"iter {it}: pa përmirësim (K={st.K}, r={r})")
    return st.pairs()
