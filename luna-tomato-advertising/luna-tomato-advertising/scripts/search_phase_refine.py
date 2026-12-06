#!/usr/bin/env python3
"""Refine each ship's continuous phase against the exact sample-level objective."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import lta  # noqa: E402
from lta.io import evaluate, load_solution, save_solution  # noqa: E402
from lta.model import TWO_PI, FastModel  # noqa: E402
from lta.solver import State  # noqa: E402


def phase_masks(model, orbit, phases):
    """Return exact binary coverage masks for a batch of phases."""
    phases = np.asarray(phases, dtype=float)
    rows = np.arange(len(phases), dtype=np.int64)[:, None]
    offsets = rows * (model.T + 1)
    flat_indices = []
    flat_weights = []
    for centers, period in zip(model._centers(orbit, phases), model.orbits[orbit][2:]):
        if centers is None:
            continue
        starts = model._starts(centers, period)
        starts = np.clip(starts, 0, model.T)
        ends = np.clip(starts + model.W, 0, model.T)
        flat_indices.extend(((offsets + starts).ravel(), (offsets + ends).ravel()))
        flat_weights.extend((np.ones(starts.size, dtype=np.int16),
                             -np.ones(ends.size, dtype=np.int16)))
    diff = np.bincount(np.concatenate(flat_indices),
                       weights=np.concatenate(flat_weights),
                       minlength=len(phases) * (model.T + 1))
    return np.cumsum(diff.reshape(len(phases), model.T + 1), axis=1)[:, :model.T]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=lta.SOLUTIONS_DIR / "search_29_checkpoint.json")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--samples-per-unit", type=int, default=4,
                        help="phase grid spacing in first-window center samples")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=29012)
    args = parser.parse_args()
    if args.passes < 1 or args.samples_per_unit < 1 or args.batch < 1:
        parser.error("passes, samples-per-unit and batch must be positive")

    udp = lta.load_udp()
    # Candidate generation is not needed here; every phase is evaluated directly.
    model = FastModel(udp, pool="aligned")
    x, _ = load_solution(args.source)
    ships = model.from_x(x)
    state = State(model)
    for orbit, phase in ships:
        state.add(orbit, phase)
    _, count, mse, valid = evaluate(udp, x)
    if len(ships) != 29:
        parser.error(f"source has {len(ships)} ships; expected a 29-ship checkpoint")
    print(f"Start: K={count}, MSE={mse:.6f}, model_error={state.err()}, valid={valid}", flush=True)

    rng = np.random.default_rng(args.seed)
    checkpoint = lta.SOLUTIONS_DIR / "search_29_checkpoint.json"
    for pass_no in range(args.passes):
        changed = False
        order = rng.permutation(state.K)
        for ship_i in order:
            ship_i = int(ship_i)
            old_full_error = state.err()
            orbit, old_phase, old_mask = state.pop(ship_i)
            base = state.cnt.copy()
            _, _, p1, p2 = model.orbits[orbit]
            # A 0.25-sample step in either periodic train resolves all integer
            # box-start changes for these equal-period Lyapunov/Axial families.
            sample_period = max(p1, p2 if p2 is not None else p1)
            n_phase = max(16, int(np.ceil(args.samples_per_unit * sample_period)))
            phases = np.linspace(0.0, TWO_PI, n_phase, endpoint=False)
            best_error = model.error(base + old_mask)
            best_phase = float(old_phase)
            best_mask = old_mask
            for start in range(0, n_phase, args.batch):
                batch_phases = phases[start:start + args.batch]
                masks = phase_masks(model, orbit, batch_phases)
                errors = np.count_nonzero(((base[None, :] + masks) > 0) != model.target, axis=1)
                local_error = int(errors.min())
                if local_error < best_error:
                    tied = np.flatnonzero(errors == local_error)
                    j = int(tied[int(rng.integers(len(tied)))])
                    best_error = local_error
                    best_phase = float(batch_phases[j])
                    best_mask = masks[j].astype(np.int16, copy=True)
            state.add(orbit, best_phase, best_mask)
            if best_error < old_full_error:
                changed = True
                print(f"Pass {pass_no + 1}: ship {ship_i}, gabimi={best_error}", flush=True)
                candidate = model.to_x(state.pairs())
                save_solution(checkpoint, candidate, udp,
                              extra={"search_error": best_error, "target_ships": 29,
                                     "method": "full phase coordinate refinement"})
                if best_error <= model.limit:
                    _, candidate_count, candidate_mse, candidate_valid = evaluate(udp, candidate)
                    if candidate_valid and candidate_count == 29:
                        save_solution(lta.SOLUTIONS_DIR / "best_x.json", candidate, udp,
                                      extra={"method": "full phase coordinate refinement"})
                        print(f"Zgjidhje e vlefshme: K={candidate_count}, MSE={candidate_mse:.6f}", flush=True)
                        return 0
        print(f"Pass {pass_no + 1} complete: error={state.err()}", flush=True)
        if not changed:
            break

    candidate = model.to_x(state.pairs())
    _, candidate_count, candidate_mse, candidate_valid = evaluate(udp, candidate)
    print(f"Final: K={candidate_count}, MSE={candidate_mse:.6f}, valid={candidate_valid}, "
          f"model_error={state.err()}", flush=True)
    return 0 if candidate_valid and candidate_count == 29 else 1


if __name__ == "__main__":
    raise SystemExit(main())
