#!/usr/bin/env python3
"""Përgatit dorëzimin për platformën Optimize.

Nëse paketa zyrtare `_submission_helper` (nga ESA) është e disponueshme dhe kredencialet janë
të konfiguruara, e përdor atë. Përndryshe shkruan një JSON me vektorin e vendimit, që mund të
ngarkohet manualisht në faqen e problemit.

    python scripts/make_submission.py solutions/best_x.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lta  # noqa: E402
from lta.io import CHALLENGE, PROBLEM, evaluate, load_solution  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution", type=Path, nargs="?", default=lta.SOLUTIONS_DIR / "best_x.json")
    ap.add_argument("--out", type=Path, default=lta.SOLUTIONS_DIR / "my_submission.json")
    args = ap.parse_args()

    udp = lta.load_udp()
    x, _ = load_solution(args.solution)
    obj, n, mse, ok = evaluate(udp, x)
    if not ok:
        print(f"Zgjidhja NUK është e vlefshme (mse={mse:.4f} > {udp.mse_thresh}). Nuk dorëzohet.")
        return 1

    try:
        from _submission_helper import create_submission  # skedar i ofruar nga ESA

        create_submission("spoc-4-luna-tomato-advertisment", PROBLEM, list(x), str(args.out))
        print("Dorëzuar përmes _submission_helper; skedari:", args.out)
    except ImportError:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"challenge": CHALLENGE, "problem": PROBLEM,
                                        "decision_vector": [float(v) for v in x]}))
        print(f"`_submission_helper` nuk u gjet. U shkrua {args.out} ({n} anije, mse={mse:.4f}).")
        print("Ngarkoje manualisht te https://optimize.esa.int/challenge/spoc-4-luna-tomato-advertising/p/tie-breaker")
    return 0


if __name__ == "__main__":
    sys.exit(main())
