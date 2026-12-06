#!/usr/bin/env python3
"""Search a fixed fleet size by systematically trying incumbent subsets."""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lta  # noqa: E402
from lta.io import evaluate, load_solution, save_solution  # noqa: E402
from lta.model import FastModel  # noqa: E402
from lta.solver import optimize_fixed_k  # noqa: E402


def worker(job):
    seed, target_k, seconds, pool_name, off_max, on_min, frac, phase_refine, checkpoint = job
    udp = lta.load_udp()
    model = FastModel(udp, pool=pool_name, off_max=off_max, on_min=on_min,
                      phase_refine=phase_refine)
    source = checkpoint if Path(checkpoint).exists() else lta.SOLUTIONS_DIR / "best_x.json"
    x, _ = load_solution(source)
    initial = model.from_x(x)
    ships, info = optimize_fixed_k(model, initial, target_k, time_budget=seconds,
                                   seed=seed, frac=frac, verbose=False)
    return (model.to_x(ships) if ships else None), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ships", type=int, default=30, help="fleet size to search for")
    parser.add_argument("--time", type=float, default=300.0, help="seconds per worker")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pool", choices=("both", "clean", "aligned"), default="both")
    parser.add_argument("--off-max", type=int, default=5,
                        help="allow this many OFF samples per candidate ship")
    parser.add_argument("--on-min", type=int, default=25,
                        help="require this many ON samples per candidate ship")
    parser.add_argument("--frac", type=float, default=1.0,
                        help="fraction of phase candidates scanned per move (1 = all)")
    parser.add_argument("--phase-refine", type=float, default=1.0,
                        help="multiply phase-grid resolution (try 2 or 3 for finer phases)")
    parser.add_argument("--out", type=Path, default=lta.SOLUTIONS_DIR / "best_x.json")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    udp = lta.load_udp()
    x0, _ = load_solution(args.out)
    initial_n = int(round(float(sum(x0[:udp.num_orbits]))))
    if args.ships >= initial_n:
        parser.error(f"--ships must be smaller than the current fleet ({initial_n})")
    if args.time <= 0 or args.workers <= 0:
        parser.error("--time and --workers must be positive")
    if not 0 < args.frac <= 1:
        parser.error("--frac must be in (0, 1]")
    if args.phase_refine < 1:
        parser.error("--phase-refine must be at least 1")

    checkpoint = args.checkpoint or (lta.SOLUTIONS_DIR / f"search_{args.ships}_checkpoint.json")
    checkpoint_error = float("inf")
    if checkpoint.exists():
        _, checkpoint_data = load_solution(checkpoint)
        checkpoint_error = checkpoint_data.get("meta", {}).get("search_error", float("inf"))

    jobs = [(args.seed + i * 1009, args.ships, args.time, args.pool,
             args.off_max, args.on_min, args.frac, args.phase_refine, str(checkpoint))
            for i in range(args.workers)]
    best_n = initial_n
    with Pool(args.workers) as workers:
        for index, (candidate, info) in enumerate(workers.map(worker, jobs), start=1):
            if candidate is None:
                print(f"Punëtori {index}: nuk prodhoi kandidat", flush=True)
                continue
            objective, count, mse, ok = evaluate(udp, candidate)
            print(f"Punëtori {index}: K={count}, MSE={mse:.6f}, e vlefshme={ok}", flush=True)
            if ok and count < best_n:
                save_solution(args.out, candidate, udp,
                              extra={"method": "fixed-K subset search", "seed": jobs[index - 1][0]})
                best_n = count
                print(f"U ruajt përmirësimi te {args.out}", flush=True)
            elif not ok and info["err"] < checkpoint_error:
                save_solution(checkpoint, candidate, udp,
                              extra={"search_error": info["err"], "target_ships": args.ships})
                checkpoint_error = info["err"]
                print(f"U ruajt kandidat për vazhdim te {checkpoint} (gabim={info['err']})", flush=True)

    print(f"Rezultati aktual: {best_n} anije")


if __name__ == "__main__":
    main()
