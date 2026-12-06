#!/usr/bin/env python3
"""Systematically ruin and rebuild small subsets of a fixed-K incumbent."""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import lta  # noqa: E402
from lta.io import evaluate, load_solution, save_solution  # noqa: E402
from lta.merge import merge_columns  # noqa: E402
from lta.model import FastModel  # noqa: E402
from lta.solver import State, descend, best_insert  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=2, help="ships removed and rebuilt together")
    parser.add_argument("--variants", type=int, default=4, help="randomized repairs per removed subset")
    parser.add_argument("--time", type=float, default=300.0, help="MILP recombination time limit")
    parser.add_argument("--off-max", type=int, default=25)
    parser.add_argument("--on-min", type=int, default=10)
    parser.add_argument("--seed", type=int, default=23001)
    args = parser.parse_args()
    if args.depth < 1 or args.variants < 1 or args.time <= 0:
        parser.error("depth, variants and time must be positive")

    udp = lta.load_udp()
    model = FastModel(udp, pool="both", off_max=args.off_max, on_min=args.on_min)
    checkpoint = lta.SOLUTIONS_DIR / "search_29_checkpoint.json"
    source = checkpoint if checkpoint.exists() else lta.SOLUTIONS_DIR / "best_x.json"
    x, _ = load_solution(source)
    ships = model.from_x(x)
    if args.depth >= len(ships):
        parser.error("depth must be smaller than the starting fleet")

    masks = [model.mask_counts(o, p) for o, p in ships]
    target_error = model.limit
    rng = np.random.default_rng(args.seed)
    best_pairs = list(ships)
    base_counts = sum(masks, np.zeros(model.T, dtype=np.int32))
    best_error = model.error(base_counts)
    columns = set(ships)
    total_subsets = 0
    tried = 0

    for removed in itertools.combinations(range(len(ships)), args.depth):
        total_subsets += 1
        removed_pairs = {(int(ships[i][0]), round(float(ships[i][1]), 9)) for i in removed}
        for variant in range(args.variants):
            st = State(model)
            kept = [ships[i] for i in range(len(ships)) if i not in removed]
            for o, p in kept:
                st.add(o, p)
            tabu = set(removed_pairs)
            window = (0, 3, 8, 16)[variant % 4]
            for _ in removed:
                tabu.update((int(o), round(float(p), 9)) for o, p in st.pairs())
                _, candidate = best_insert(st, rng, 1.0, tabu, explore_window=window)
                if candidate is None:
                    _, candidate = best_insert(st, rng, 1.0)
                st.add(*candidate)
                tabu.add((int(candidate[0]), round(float(candidate[1]), 9)))
            error = st.err()
            tried += 1
            if error < best_error:
                best_error, best_pairs = error, st.pairs()
                print(f"Përmirësim: gabimi={best_error}, subset={removed}, variant={variant}", flush=True)
            if error <= target_error:
                descend(st, rng, 1.0, float("inf"), max_passes=20)
                candidate_x = model.to_x(st.pairs())
                _, count, mse, valid = evaluate(udp, candidate_x)
                print(f"U gjet kandidat: K={count}, MSE={mse:.6f}, valid={valid}", flush=True)
                if valid and count < len(ships):
                    save_solution(lta.SOLUTIONS_DIR / "best_x.json", candidate_x, udp,
                                  extra={"method": "systematic pair ruin-recreate"})
                    return 0
            if error <= target_error + max(50, model.T // 30) and len(columns) < 4000:
                columns.update(st.pairs())

    print(f"Ruin-recreate: {total_subsets} subsets, {tried} variants; "
          f"best error={best_error} / limit={target_error}", flush=True)
    checkpoint_x = model.to_x(best_pairs)
    if best_error < model.limit + max(50, model.T // 30):
        save_solution(checkpoint, checkpoint_x, udp,
                      extra={"search_error": best_error, "target_ships": len(best_pairs)})
        print(f"Checkpoint saved: {checkpoint}", flush=True)
    if len(columns) > len(best_pairs):
        merged = merge_columns(model, columns, cap=len(best_pairs),
                               time_limit=args.time, verbose=True)
        if merged:
            candidate_x = model.to_x(merged)
            _, count, mse, valid = evaluate(udp, candidate_x)
            print(f"MILP: K={count}, MSE={mse:.6f}, valid={valid}", flush=True)
            current_x, _ = load_solution(lta.SOLUTIONS_DIR / "best_x.json")
            current_k = int(round(float(sum(current_x[:udp.num_orbits]))))
            if valid and count < current_k:
                save_solution(lta.SOLUTIONS_DIR / "best_x.json", candidate_x, udp,
                              extra={"method": "systematic neighborhood pool + MILP"})
                print("U ruajt zgjidhje e re", flush=True)
                return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
