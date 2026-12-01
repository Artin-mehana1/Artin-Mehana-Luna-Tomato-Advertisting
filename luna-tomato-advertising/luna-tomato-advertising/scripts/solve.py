#!/usr/bin/env python3
"""Ekzekuton zgjidhësin (ILS) me disa fara në paralel dhe ruan zgjidhjen më të mirë.

Shembull:
    python scripts/solve.py --time 600 --seeds 0 1 --workers 2
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import lta  # noqa: E402
from lta.io import evaluate, load_solution, save_solution  # noqa: E402
from lta.model import FastModel  # noqa: E402
from lta.solver import optimize  # noqa: E402


def run_seed(args):
    seed, time_budget, frac, stall = args
    udp = lta.load_udp()
    model = FastModel(udp)
    ships, info = optimize(model, time_budget=time_budget, seed=seed, frac=frac, stall_limit=stall,
                           verbose=True)
    return seed, ships, info


def polish(udp, model, ships):
    """Provo të heqësh anije një nga një, duke përdorur vlerësuesin e saktë të udp."""
    ships = list(ships)
    changed = True
    while changed and len(ships) > 1:
        changed = False
        for i in range(len(ships)):
            trial = ships[:i] + ships[i + 1:]
            if evaluate(udp, model.to_x(trial))[3]:
                ships, changed = trial, True
                break
    return ships


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--time", type=float, default=300.0, help="sekonda për çdo farë")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--frac", type=float, default=0.35, help="pjesa e kandidatëve që vlerësohet në çdo hap")
    ap.add_argument("--stall", type=int, default=40, help="shkundje pa përmirësim para riniseve")
    ap.add_argument("--out", type=Path, default=lta.SOLUTIONS_DIR / "best_x.json")
    args = ap.parse_args()

    jobs = [(s, args.time, args.frac, args.stall) for s in args.seeds]
    if args.workers > 1 and len(jobs) > 1:
        with Pool(args.workers) as pool:
            results = pool.map(run_seed, jobs)
    else:
        results = [run_seed(j) for j in jobs]

    udp = lta.load_udp()
    model = FastModel(udp)
    best = None
    summary = []
    for seed, ships, info in results:
        ships = polish(udp, model, ships) if info["feasible"] else ships
        x = model.to_x(ships)
        obj, n, mse, ok = evaluate(udp, x)
        summary.append({"seed": seed, "num_spacecraft": n, "mse": mse, "feasible": ok,
                        "seconds": info["seconds"], "history": info["history"]})
        print(f"seed {seed}: anije={n} mse={mse:.5f} e_vlefshme={ok}")
        if ok and (best is None or n < best[0]):
            best = (n, x)

    lta.RESULTS_DIR.mkdir(exist_ok=True)
    (lta.RESULTS_DIR / "last_run.json").write_text(json.dumps(summary, indent=2))

    if best is None:
        print("Asnjë zgjidhje e vlefshme nuk u gjet; nuk ruhet asgjë.")
        return 1
    # ruaj vetëm nëse është më e mirë se ajo ekzistuese
    if args.out.exists():
        _, old = load_solution(args.out)
        if old.get("feasible") and old["num_spacecraft"] <= best[0]:
            print(f"Zgjidhja ekzistuese ({old['num_spacecraft']} anije) është njësoj ose më e mirë; nuk e mbishkruaj.")
            return 0
    save_solution(args.out, best[1], udp, extra={"time_per_seed": args.time, "seeds": args.seeds})
    print(f"U ruajt {args.out} me {best[0]} anije.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
