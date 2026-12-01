#!/usr/bin/env python3
"""Vlerëson një zgjidhje JSON me vlerësuesin zyrtar të ESA-s (udp.fitness).

    python scripts/evaluate.py solutions/best_x.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import lta  # noqa: E402
from lta.io import evaluate, load_solution  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution", type=Path, nargs="?", default=lta.SOLUTIONS_DIR / "best_x.json")
    args = ap.parse_args()

    udp = lta.load_udp()
    x, meta = load_solution(args.solution)
    lb, ub = udp.get_bounds()
    assert len(x) == len(lb), f"gjatësia {len(x)} != {len(lb)}"
    assert np.all(x >= np.array(lb) - 1e-12) and np.all(x <= np.array(ub) + 1e-12), "jashtë kufijve"
    obj, n, mse, ok = evaluate(udp, x)

    print(f"Zgjidhja            : {args.solution}")
    print(f"Dimensione          : {len(x)}")
    print(f"Anije gjithsej      : {n}")
    print(f"MSE                 : {mse:.6f}  (pragu {udp.mse_thresh})")
    print(f"E vlefshme          : {ok}")
    print(f"Objektivi (udp)     : {obj}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
