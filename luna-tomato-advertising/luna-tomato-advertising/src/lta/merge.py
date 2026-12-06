"""
Bashkim zgjidhjesh me MILP ("solution merging" / set-partitioning heuristic).

1. Shumë ekzekutime ILS të pavarura mbledhin kolonat (orbitë, fazë) të të gjitha gjendjeve të mira
   (`optimize(..., collector=set())`). Këto kolona janë të pajtueshme me njëra-tjetrën, sepse vijnë nga minimume lokale.
2. `merge_columns` zgjidh saktësisht (HiGHS) cilat kolona të zgjidhen që gabimi të jetë <= kufiri me sa më pak anije.

Modeli (union i saktë, jo kufi i sipërm):
  x_c ∈ {0,1} (kolona c zgjidhet), y_i ∈ [0,1] (kampioni ON i mbuluar), z_j ∈ [0,1] (kampioni OFF i mbuluar)
  y_i <= Σ_{c ∋ i} x_c ;  z_j >= x_c  për çdo c që mbulon OFF j
  (NON − Σ y_i) + Σ z_j <= kufiri ;  Σ_{c në orbitën o} x_c <= 5 ;  Σ x_c <= CAP
  minimizo Σ x_c
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp


def merge_columns(model, cols, cap, time_limit=600.0, verbose=True):
    """cols: kolekcion çiftesh (orb, ph). Kthen listën e zgjedhur (orb, ph) ose None nëse MILP s'gjen zgjidhje."""
    cols = sorted(set((int(orb), float(phase)) for orb, phase in cols))
    n = len(cols)
    if n == 0 or cap <= 0:
        return None
    T = model.T
    on_idx = np.nonzero(model.target)[0]
    off_idx = np.nonzero(~model.target)[0]
    NON, NOFF = len(on_idx), len(off_idx)
    pos_on = -np.ones(T, dtype=np.int64)
    pos_on[on_idx] = np.arange(NON)
    pos_off = -np.ones(T, dtype=np.int64)
    pos_off[off_idx] = np.arange(NOFF)
    ron, con, rof, cof = [], [], [], []
    for c, (o, ph) in enumerate(cols):
        cov = model.mask_counts(o, ph) > 0
        a = pos_on[np.nonzero(cov & model.target)[0]]
        b = pos_off[np.nonzero(cov & ~model.target)[0]]
        ron.append(a)
        con.append(np.full(len(a), c))
        rof.append(b)
        cof.append(np.full(len(b), c))
    ron, con, rof, cof = map(np.concatenate, (ron, con, rof, cof))
    Aon = sp.csr_matrix((np.ones(len(ron)), (ron, con)), shape=(NON, n))
    orbs = np.array([o for o, _ in cols])

    k = len(rof)
    zero = sp.csr_matrix
    M1 = sp.hstack([-Aon, sp.identity(NON), zero((NON, NOFF))])
    M2 = sp.csr_matrix(np.concatenate([np.zeros(n), -np.ones(NON), np.ones(NOFF)])[None, :])
    M3 = sp.hstack([zero((np.ones(k), (np.arange(k), cof)), shape=(k, n)), zero((k, NON)),
                    zero((-np.ones(k), (np.arange(k), rof)), shape=(k, NOFF))])
    uo = np.unique(orbs)
    om = {o: i for i, o in enumerate(uo)}
    M4 = sp.hstack([zero((np.ones(n), ([om[o] for o in orbs], np.arange(n))), shape=(len(uo), n)),
                    zero((len(uo), NON + NOFF))])
    M5 = sp.csr_matrix(np.concatenate([np.ones(n), np.zeros(NON + NOFF)])[None, :])
    cons = [LinearConstraint(M1.tocsr(), -np.inf, 0),
            LinearConstraint(M2, -np.inf, model.limit - NON),
            LinearConstraint(M3.tocsr(), -np.inf, 0),
            LinearConstraint(M4.tocsr(), -np.inf, model.max_per_orbit),
            LinearConstraint(M5, -np.inf, cap)]
    # x and y are binary: y must describe actual ON-sample coverage, not a
    # fractional relaxation that could make an infeasible signal look valid.
    integrality = np.concatenate([np.ones(n + NON), np.zeros(NOFF)])
    t = time.time()
    res = milp(np.concatenate([np.ones(n), np.zeros(NON + NOFF)]), constraints=cons, integrality=integrality,
               bounds=Bounds(0, 1), options={"time_limit": time_limit, "disp": False})
    if verbose:
        print(f"MILP bashkimi: {n} kolona, cap={cap}, status={res.status}, {time.time() - t:.0f}s", flush=True)
    if res.x is None:
        return None
    return [cols[c] for c in np.nonzero(res.x[:n] > 0.5)[0]]
