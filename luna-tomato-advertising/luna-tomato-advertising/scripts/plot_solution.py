#!/usr/bin/env python3
"""Vizaton sinjalin objektiv kundrejt sinjalit të rindërtuar nga zgjidhja.

    python scripts/plot_solution.py solutions/best_x.json  ->  results/signal.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import lta  # noqa: E402
from lta.io import load_solution  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution", type=Path, nargs="?", default=lta.SOLUTIONS_DIR / "best_x.json")
    ap.add_argument("--out", type=Path, default=lta.RESULTS_DIR / "signal.png")
    args = ap.parse_args()

    udp = lta.load_udp()
    x, _ = load_solution(args.solution)
    sel, phases = udp._decode_chromosome(x)
    A = udp._build_occultation_matrix(sel, phases)
    rec = np.clip(A @ np.ones(A.shape[1]), 0, 1)
    mse = float(np.mean((rec - udp.target_signal) ** 2))

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    a1.plot(udp.t, udp.target_signal, color="tab:blue")
    a1.set_title(f'Sinjali objektiv (Morse): "{udp.message.strip()}"')
    a2.plot(udp.t, rec, color="tab:green")
    a2.set_title(f"Sinjali i rindërtuar — {int(np.sum(sel))} anije, MSE = {mse:.4f}")
    a3.fill_between(udp.t, np.abs(rec - udp.target_signal), color="tab:red", step="mid")
    a3.set_title("Gabimi absolut")
    a3.set_xlabel("Koha (ditë)")
    for a in (a1, a2, a3):
        a.set_ylim(0, 1.1)
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print("U ruajt", args.out)


if __name__ == "__main__":
    main()
