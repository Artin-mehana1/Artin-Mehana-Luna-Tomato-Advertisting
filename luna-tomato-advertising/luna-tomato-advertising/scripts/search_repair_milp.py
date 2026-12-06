#!/usr/bin/env python3
"""Ruin a small incumbent neighborhood and repair it with an exact MILP."""
import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402

import lta  # noqa: E402
from lta.io import evaluate, load_solution, save_solution  # noqa: E402
from lta.model import FastModel  # noqa: E402
from lta.solver import State  # noqa: E402


def candidate_pool(model, base, limit, per_group, per_orbit):
    weights = model.prefix_weights(base.cnt)
    capacity = base.orb_count < model.max_per_orbit
    forbidden = {(int(o), round(float(p), 9)) for o, p in base.pairs()}
    pool = []
    for gr in model.groups:
        cost = (weights[gr.b1] - weights[gr.a1]).sum(axis=1)
        if gr.a2 is not None:
            cost = cost + (weights[gr.b2] - weights[gr.a2]).sum(axis=1)
        cost = cost + 10**6 * (~capacity[gr.orb])
        k = min(per_group, len(cost))
        idx = np.argpartition(cost, k - 1)[:k]
        pool.extend((int(cost[j]), int(gr.orb[j]), float(gr.ph[j])) for j in idx)
    pool.sort(key=lambda x: x[0])
    chosen, orbit_counts, seen = [], {}, set()
    for _, orbit, phase in pool:
        key = (orbit, round(phase, 9))
        if key in forbidden or key in seen or orbit_counts.get(orbit, 0) >= per_orbit:
            continue
        chosen.append((orbit, phase))
        seen.add(key)
        orbit_counts[orbit] = orbit_counts.get(orbit, 0) + 1
        if len(chosen) >= limit:
            break
    return chosen


def repair(model, base, columns, cap, time_limit):
    """Minimize error first, then number of added ships, with a soft error slack."""
    columns = list(columns)
    n, T = len(columns), model.T
    if not n:
        return None
    on_idx = np.flatnonzero(model.target & (base.cnt == 0))
    off_idx = np.flatnonzero((~model.target) & (base.cnt == 0))
    NON, NOFF = len(on_idx), len(off_idx)
    pos_on = -np.ones(T, dtype=np.int64)
    pos_on[on_idx] = np.arange(NON)
    pos_off = -np.ones(T, dtype=np.int64)
    pos_off[off_idx] = np.arange(NOFF)
    ron, con, rof, cof = [], [], [], []
    for c, (orbit, phase) in enumerate(columns):
        covered = model.mask_counts(orbit, phase) > 0
        a = pos_on[np.flatnonzero(covered & model.target & (base.cnt == 0))]
        b = pos_off[np.flatnonzero(covered & (~model.target) & (base.cnt == 0))]
        ron.append(a)
        con.append(np.full(len(a), c))
        rof.append(b)
        cof.append(np.full(len(b), c))
    ron, con, rof, cof = map(np.concatenate, (ron, con, rof, cof))
    Aon = sp.csr_matrix((np.ones(len(ron)), (ron, con)), shape=(NON, n))
    orbit_ids = np.array([o for o, _ in columns])
    unique_orbits = np.unique(orbit_ids)
    orbit_map = {o: i for i, o in enumerate(unique_orbits)}
    row_mats = []

    # y_on <= Aon*x: every positive sample declared covered must really be hit.
    M1 = sp.hstack([-Aon, sp.identity(NON), sp.csr_matrix((NON, NOFF + 1))]).tocsr()
    row_mats.append(LinearConstraint(M1, -np.inf, 0))

    # Error = uncovered positives + existing false positives + newly hit negatives.
    # The slack lets an infeasible repair still return its closest candidate.
    M2 = sp.csr_matrix(np.concatenate([
        np.zeros(n), -np.ones(NON), np.ones(NOFF), [-1.0]
    ])[None, :])
    base_false = int(np.count_nonzero((base.cnt > 0) & (~model.target)))
    rhs = model.limit - base_false - NON
    row_mats.append(LinearConstraint(M2, -np.inf, rhs))

    k = len(rof)
    if k:
        M3 = sp.hstack([
            sp.csr_matrix((np.ones(k), (np.arange(k), cof)), shape=(k, n)),
            sp.csr_matrix((k, NON)),
            sp.csr_matrix((-np.ones(k), (np.arange(k), rof)), shape=(k, NOFF)),
            sp.csr_matrix((k, 1)),
        ]).tocsr()
        row_mats.append(LinearConstraint(M3, -np.inf, 0))

    remaining = np.array([model.max_per_orbit - base.orb_count[o] for o in unique_orbits])
    M4 = sp.hstack([
        sp.csr_matrix((np.ones(n), ([orbit_map[o] for o in orbit_ids], np.arange(n))),
                      shape=(len(unique_orbits), n)),
        sp.csr_matrix((len(unique_orbits), NON + NOFF + 1)),
    ]).tocsr()
    row_mats.append(LinearConstraint(M4, -np.inf, remaining))
    M5 = sp.csr_matrix(np.concatenate([np.ones(n), np.zeros(NON + NOFF + 1)])[None, :])
    row_mats.append(LinearConstraint(M5, -np.inf, cap))

    integrality = np.concatenate([np.ones(n + NON), np.zeros(NOFF + 1)])
    objective = np.concatenate([np.ones(n), np.zeros(NON + NOFF), [1000.0]])
    lower = np.zeros(n + NON + NOFF + 1)
    upper = np.ones_like(lower)
    upper[-1] = T
    t0 = time.time()
    result = milp(objective, constraints=row_mats, integrality=integrality,
                  bounds=Bounds(lower, upper),
                  options={"time_limit": time_limit, "disp": False})
    elapsed = time.time() - t0
    print(f"  repair MILP: {n} kolona, status={result.status}, {elapsed:.0f}s", flush=True)
    if result.x is None:
        return None
    selected = np.flatnonzero(result.x[:n] > 0.5)
    return [columns[i] for i in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=lta.SOLUTIONS_DIR / "search_29_checkpoint.json")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--subsets", type=int, default=3)
    parser.add_argument("--pool-size", type=int, default=1800)
    parser.add_argument("--per-group", type=int, default=3000)
    parser.add_argument("--per-orbit", type=int, default=8)
    parser.add_argument("--time", type=float, default=240.0,
                        help="time limit per repair MILP")
    args = parser.parse_args()
    if min(args.depth, args.subsets, args.pool_size, args.per_group, args.per_orbit) < 1:
        parser.error("search limits must be positive")
    if args.time <= 0:
        parser.error("--time must be positive")

    udp = lta.load_udp()
    model = FastModel(udp, pool="both", off_max=25, on_min=10)
    x, _ = load_solution(args.source)
    pairs = model.from_x(x)
    if args.depth >= len(pairs):
        parser.error("depth must be smaller than the starting fleet")
    masks = [model.mask_counts(o, p) for o, p in pairs]
    full_counts = np.sum(masks, axis=0, dtype=np.int32)
    subset_bases = []
    for removed in itertools.combinations(range(len(pairs)), args.depth):
        counts = full_counts.copy()
        for i in removed:
            counts -= masks[i]
        subset_bases.append((model.error(counts), removed, counts))
    subset_bases.sort(key=lambda item: item[0])

    _, start_count, start_mse, start_valid = evaluate(udp, x)
    print(f"Start: K={start_count}, MSE={start_mse:.6f}, "
          f"error={model.error(full_counts)}, candidates={model.n_candidates}", flush=True)
    best_error = model.error(full_counts)
    best_pairs = pairs
    checkpoint = lta.SOLUTIONS_DIR / "search_29_checkpoint.json"
    for rank, (_, removed, base_counts) in enumerate(subset_bases[:args.subsets], start=1):
        kept = [p for i, p in enumerate(pairs) if i not in removed]
        base = State(model)
        for pair in kept:
            base.add(*pair)
        if not np.array_equal(base.cnt, base_counts):
            raise RuntimeError("base state count mismatch")
        columns = candidate_pool(model, base, args.pool_size, args.per_group, args.per_orbit)
        columns.extend(pairs[i] for i in removed)
        columns = list(dict.fromkeys(columns))
        print(f"Repair {rank}/{args.subsets}: removed={removed}, "
              f"base_error={model.error(base.cnt)}, pool={len(columns)}", flush=True)
        selected = repair(model, base, columns, args.depth, args.time)
        if selected is None:
            continue
        trial = kept + selected
        trial_state = State(model)
        for pair in trial:
            trial_state.add(*pair)
        error = trial_state.err()
        candidate_x = model.to_x(trial)
        _, count, mse, valid = evaluate(udp, candidate_x)
        print(f"  Result: K={count}, error={error}, MSE={mse:.6f}, valid={valid}", flush=True)
        if error < best_error and count == 29:
            best_error, best_pairs = error, trial
            save_solution(checkpoint, candidate_x, udp,
                          extra={"search_error": error, "target_ships": 29,
                                 "method": "large-neighborhood MILP repair"})
        if valid and count < 30:
            save_solution(lta.SOLUTIONS_DIR / "best_x.json", candidate_x, udp,
                          extra={"method": "large-neighborhood MILP repair"})
            print(f"Valid improvement saved: K={count}, MSE={mse:.6f}", flush=True)
            return 0

    print(f"Best error after repair: {best_error} / limit={model.limit}", flush=True)
    return 0 if best_error <= model.limit else 1


if __name__ == "__main__":
    raise SystemExit(main())
