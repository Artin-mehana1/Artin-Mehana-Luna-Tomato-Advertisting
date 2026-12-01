from pathlib import Path

import numpy as np
import pytest

import lta
from lta.io import evaluate, load_solution

SOLUTION = lta.SOLUTIONS_DIR / "best_x.json"


@pytest.mark.skipif(not SOLUTION.exists(), reason="nuk ka zgjidhje të ruajtur")
def test_saved_solution_is_feasible(udp):
    x, meta = load_solution(SOLUTION)
    lb, ub = udp.get_bounds()
    assert len(x) == len(lb)
    assert np.all(x >= np.array(lb) - 1e-12) and np.all(x <= np.array(ub) + 1e-12)
    obj, n, mse, ok = evaluate(udp, x)
    assert ok, f"mse={mse}"
    assert obj == n == meta["num_spacecraft"]
    # asnjë orbitë nuk ka më shumë se 5 anije
    assert np.all(np.round(x[: udp.num_orbits]) <= udp.max_per_orbit)


def test_solver_finds_feasible_solution_quickly(model):
    """Provë e shpejtë (nuk synon rezultatin më të mirë): zgjidhësi duhet të prodhojë zgjidhje të vlefshme."""
    from lta.solver import optimize

    ships, info = optimize(model, time_budget=90, seed=0, verbose=False)
    assert info["feasible"], f"nuk u gjet zgjidhje e vlefshme, gabim={info['err']}"
    assert len(ships) <= 60
