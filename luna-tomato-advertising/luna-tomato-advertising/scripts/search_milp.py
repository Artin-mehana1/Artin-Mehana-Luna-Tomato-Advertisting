#!/usr/bin/env python3
"""Build a per-orbit phase pool and search it directly with the MILP master."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import lta  # noqa: E402
from lta.io import evaluate, load_solution, save_solution  # noqa: E402
from lta.merge import merge_columns  # noqa: E402
from lta.model import FastModel  # noqa: E402


def candidate_scores(model, group):
    padded_on = np.zeros(model.T + 2 * model.W, dtype=np.int64)
    padded_off = np.zeros_like(padded_on)
    padded_on[model.W:model.W + model.T] = model.target
    padded_off[model.W:model.W + model.T] = ~model.target
    on_prefix = np.concatenate(([0], np.cumsum(padded_on)))
    off_prefix = np.concatenate(([0], np.cumsum(padded_off)))
    on = (on_prefix[group.b1] - on_prefix[group.a1]).sum(axis=1)
    off = (off_prefix[group.b1] - off_prefix[group.a1]).sum(axis=1)
    if group.a2 is not None:
        on += (on_prefix[group.b2] - on_prefix[group.a2]).sum(axis=1)
        off += (off_prefix[group.b2] - off_prefix[group.a2]).sum(axis=1)
    # Penalize redundant box overlap so the shortlist favors distinct coverage.
    return model.target.sum() - on + off


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ships", type=int, default=29)
    parser.add_argument("--per-orbit", type=int, default=5)
    parser.add_argument("--time", type=float, default=300.0)
    parser.add_argument("--off-max", type=int, default=25)
    parser.add_argument("--on-min", type=int, default=10)
    parser.add_argument("--out", type=Path, default=lta.SOLUTIONS_DIR / "best_x.json")
    parser.add_argument("--seed-solution", type=Path,
                        default=lta.SOLUTIONS_DIR / "search_29_checkpoint.json",
                        help="include columns from a saved fixed-K near-solution")
    args = parser.parse_args()
    if args.ships < 1 or args.per_orbit < 1 or args.time <= 0:
        parser.error("ships, per-orbit and time must be positive")

    udp = lta.load_udp()
    model = FastModel(udp, pool="both", off_max=args.off_max, on_min=args.on_min)
    phase_buckets = [[] for _ in range(model.n_orbits)]
    for group in model.groups:
        scores = candidate_scores(model, group)
        for orb in np.unique(group.orb):
            idx = np.flatnonzero(group.orb == orb)
            count = min(args.per_orbit, len(idx))
            local = idx[np.argpartition(scores[idx], count - 1)[:count]]
            phase_buckets[int(orb)].extend(
                (int(orb), float(group.ph[i]), float(scores[i])) for i in local
            )

    columns = set()
    for bucket in phase_buckets:
        bucket.sort(key=lambda item: item[2])
        columns.update((orb, phase) for orb, phase, _ in bucket[:args.per_orbit])
    incumbent_x, _ = load_solution(args.out)
    columns.update(model.from_x(incumbent_x))
    if args.seed_solution and args.seed_solution.exists():
        seed_x, _ = load_solution(args.seed_solution)
        columns.update(model.from_x(seed_x))
    print(f"Candidate pool: {len(columns)} orbit-phase columns", flush=True)

    merged = merge_columns(model, columns, cap=args.ships,
                           time_limit=args.time, verbose=True)
    if merged is None:
        print("MILP did not find a feasible candidate in this pool", flush=True)
        return 1
    candidate = model.to_x(merged)
    objective, count, mse, ok = evaluate(udp, candidate)
    print(f"Result: K={count}, MSE={mse:.6f}, valid={ok}", flush=True)
    if ok and count < int(round(float(sum(incumbent_x[:udp.num_orbits])))):
        save_solution(args.out, candidate, udp,
                      extra={"method": "per-orbit phase pool + MILP"})
        print(f"Improvement saved to {args.out}", flush=True)
        return 0
    print("The saved best solution was not improved", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
