#!/usr/bin/env python3
"""Metoda më e fortë: mbledh kolona nga shumë ILS të pavarur, pastaj i bashkon me MILP (HiGHS).

    python scripts/solve.py --rounds 3 --collect-time 600 --merge-time 900 --workers 2

Çdo raund: (1) `workers` procese mbledhin kolona për `collect-time` sekonda; (2) MILP kërkon K-1 anije mbi gjithë kolonat e
mbledhura deri tani (nisur nga zgjidhja më e mirë aktuale); nëse gjen, e ruan dhe vazhdon me K-2 e kështu me radhë.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lta  # noqa: E402
from lta.io import evaluate, load_solution, save_solution  # noqa: E402
from lta.merge import merge_columns  # noqa: E402
from lta.model import FastModel  # noqa: E402
from lta.solver import optimize  # noqa: E402

CONFIGS = [None, (10, 38), (5, 25), (12, 30), (8, 34)]  # None = kandidatët e plota aligned + clean
FRACS = (0.2, 0.35, 0.5, 0.75)


def collect(args):
    seed0, total_time, per_run = args
    udp = lta.load_udp()
    models = {}
    cols, t0, k = set(), time.time(), 0
    while time.time() - t0 < total_time:
        config = CONFIGS[k % len(CONFIGS)]
        if config not in models:
            if config is None:
                models[config] = FastModel(udp, pool="both")
            else:
                models[config] = FastModel(udp, pool="clean", off_max=config[0], on_min=config[1])
        m = models[config]
        optimize(m, time_budget=per_run, seed=seed0 + k, frac=FRACS[k % len(FRACS)],
                 stall_limit=20, verbose=False, collector=cols)
        k += 1
    return cols


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--collect-time", type=float, default=300.0)
    ap.add_argument("--per-run", type=float, default=30.0, help="sekonda për çdo ILS të vetëm")
    ap.add_argument("--merge-time", type=float, default=600.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=lta.SOLUTIONS_DIR / "best_x.json")
    args = ap.parse_args()

    udp = lta.load_udp()
    model = FastModel(udp, pool="aligned")
    all_cols = set()
    x, meta = load_solution(args.out)
    best = model.from_x(x)
    all_cols.update((o, round(p, 9)) for o, p in best)
    print(f"Fillim: {len(best)} anije nga {args.out}", flush=True)

    for rnd in range(args.rounds):
        jobs = [(args.seed + 1000 * (rnd * args.workers + w), args.collect_time, args.per_run)
                for w in range(args.workers)]
        with Pool(args.workers) as pool:
            for cols in pool.map(collect, jobs):
                all_cols |= cols
        print(f"Raundi {rnd + 1}: {len(all_cols)} kolona unike", flush=True)
        while len(best) > 1:
            sol = merge_columns(model, all_cols, cap=len(best) - 1, time_limit=args.merge_time)
            if sol is None:
                break
            xs = model.to_x(sol)
            obj, n, mse, ok = evaluate(udp, xs)
            if not ok or n >= len(best):
                break
            best = sol
            save_solution(args.out, xs, udp, extra={"method": "ILS column pool + MILP merge"})
            print(f"  U gjet {n} anije (mse={mse:.5f}); ruajtur në {args.out}", flush=True)
    print(f"Përfundim: {len(best)} anije")


if __name__ == "__main__":
    main()
