#!/usr/bin/env python3
"""Exact two-ship exchange using pairwise union scoring over broad phase pools."""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import lta  # noqa: E402
from lta.io import evaluate, load_solution, save_solution  # noqa: E402
from lta.model import FastModel  # noqa: E402
from lta.solver import State  # noqa: E402


def top_candidates(model, base, per_group, max_candidates, per_orbit):
    weights = model.prefix_weights(base.cnt)
    full = base.full_mask()
    forbidden = {(int(o), round(float(p), 9)) for o, p in base.pairs()}
    pool = []
    for gr in model.groups:
        cost = (weights[gr.b1] - weights[gr.a1]).sum(axis=1)
        if gr.a2 is not None:
            cost += (weights[gr.b2] - weights[gr.a2]).sum(axis=1)
        if full is not None:
            cost = cost + 10**6 * full[gr.orb]
        k = min(per_group, len(cost))
        idx = np.argpartition(cost, k - 1)[:k]
        pool.extend((int(cost[j]), int(gr.orb[j]), float(gr.ph[j])) for j in idx)
    pool.sort(key=lambda item: item[0])
    chosen, counts, seen = [], {}, set()
    for _, orbit, phase in pool:
        key = (orbit, round(phase, 9))
        if key in forbidden or key in seen:
            continue
        if counts.get(orbit, 0) >= per_orbit:
            continue
        chosen.append((orbit, phase))
        counts[orbit] = counts.get(orbit, 0) + 1
        seen.add(key)
        if len(chosen) >= max_candidates:
            break
    return chosen


def best_pair(model, base, candidates):
    if len(candidates) < 2:
        return None
    target = model.target
    uncovered_on = target & (base.cnt == 0)
    uncovered_off = (~target) & (base.cnt == 0)
    on_missing = int(uncovered_on.sum())
    off_already = int(np.count_nonzero((base.cnt > 0) & (~target)))
    masks = np.stack([model.mask_counts(o, p) > 0 for o, p in candidates])
    hit_on = masks[:, uncovered_on]
    hit_off = masks[:, uncovered_off]
    union_on = np.count_nonzero(hit_on[:, None, :] | hit_on[None, :, :], axis=2)
    union_off = np.count_nonzero(hit_off[:, None, :] | hit_off[None, :, :], axis=2)
    errors = on_missing - union_on + off_already + union_off

    orbits = np.asarray([o for o, _ in candidates])
    orbit_counts = base.orb_count
    invalid = np.zeros(errors.shape, dtype=bool)
    for i, oi in enumerate(orbits):
        for j, oj in enumerate(orbits):
            if oi == oj and orbit_counts[oi] + 2 > model.max_per_orbit:
                invalid[i, j] = True
            if i == j or (oi == oj and abs(candidates[i][1] - candidates[j][1]) <= 1e-9):
                invalid[i, j] = True
    errors[invalid] = model.T + 1
    i, j = np.unravel_index(int(np.argmin(errors)), errors.shape)
    if int(errors[i, j]) > model.T:
        return None
    return int(errors[i, j]), candidates[i], candidates[j]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=lta.SOLUTIONS_DIR / "search_29_checkpoint.json")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--top", type=int, default=96)
    parser.add_argument("--per-group", type=int, default=512)
    parser.add_argument("--per-orbit", type=int, default=3)
    args = parser.parse_args()
    if min(args.passes, args.top, args.per_group, args.per_orbit) < 1:
        parser.error("all search limits must be positive")

    udp = lta.load_udp()
    model = FastModel(udp, pool="both", off_max=25, on_min=10)
    x, _ = load_solution(args.source)
    start_pairs = model.from_x(x)
    if len(start_pairs) != 29:
        parser.error(f"source has {len(start_pairs)} ships; expected 29")
    state = State(model)
    for pair in start_pairs:
        state.add(*pair)
    _, n, mse, valid = evaluate(udp, x)
    print(f"Start: K={n}, MSE={mse:.6f}, error={state.err()}, candidates={model.n_candidates}", flush=True)

    checkpoint = lta.SOLUTIONS_DIR / "search_29_checkpoint.json"
    for pass_no in range(args.passes):
        origin = state.pairs()
        best_error = state.err()
        best_pairs = origin
        for removed in itertools.combinations(range(len(origin)), 2):
            kept = [p for i, p in enumerate(origin) if i not in removed]
            base = State(model)
            for pair in kept:
                base.add(*pair)
            candidates = top_candidates(model, base, args.per_group, args.top, args.per_orbit)
            result = best_pair(model, base, candidates)
            if result is None:
                continue
            error, first, second = result
            if error >= best_error:
                continue
            trial = kept + [first, second]
            verify = State(model)
            for pair in trial:
                verify.add(*pair)
            actual = verify.err()
            if actual != error:
                raise RuntimeError(f"pair score mismatch: predicted {error}, actual {actual}")
            best_error, best_pairs = actual, trial
            print(f"Pass {pass_no + 1}: error={best_error}, removed={removed}, "
                  f"inserted={first[0]}:{first[1]:.6f},{second[0]}:{second[1]:.6f}", flush=True)
            candidate_x = model.to_x(best_pairs)
            save_solution(checkpoint, candidate_x, udp,
                          extra={"search_error": best_error, "target_ships": 29,
                                 "method": "pairwise exact union exchange"})
            if best_error <= model.limit:
                _, count, candidate_mse, candidate_valid = evaluate(udp, candidate_x)
                if candidate_valid and count == 29:
                    save_solution(lta.SOLUTIONS_DIR / "best_x.json", candidate_x, udp,
                                  extra={"method": "pairwise exact union exchange"})
                    print(f"Valid solution: K={count}, MSE={candidate_mse:.6f}", flush=True)
                    return 0
        print(f"Pass {pass_no + 1} complete: best error={best_error}", flush=True)
        if best_error >= state.err():
            break
        state = State(model)
        for pair in best_pairs:
            state.add(*pair)

    candidate_x = model.to_x(state.pairs())
    _, count, mse, valid = evaluate(udp, candidate_x)
    print(f"Final: K={count}, MSE={mse:.6f}, valid={valid}, error={state.err()}", flush=True)
    return 0 if valid and count == 29 else 1


if __name__ == "__main__":
    raise SystemExit(main())
