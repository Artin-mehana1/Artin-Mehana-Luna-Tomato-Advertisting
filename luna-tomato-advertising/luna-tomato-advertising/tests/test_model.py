import numpy as np


def test_problem_dimensions(udp):
    assert (udp.num_dro, udp.num_lyap, udp.num_axial) == (188, 291, 300)
    assert len(udp.get_bounds()[0]) == 4674
    assert len(udp.t) == 2710


def test_fast_model_matches_udp_single_ship(udp, model):
    """Modeli i shpejtë duhet të japë të njëjtin MSE si udp.fitness për anije të vetme."""
    rng = np.random.default_rng(0)
    for o in rng.integers(0, model.n_orbits, 40):
        ph = float(rng.uniform(0, 2 * np.pi))
        cnt = model.mask_counts(int(o), ph)
        fast = np.mean((np.clip(cnt, 0, 1) - udp.target_signal) ** 2)
        _, _, exact = udp.fitness(model.to_x([(int(o), ph)]), postprocess=True)
        assert abs(fast - exact) < 1e-9


def test_fast_model_matches_udp_many_ships(udp, model):
    rng = np.random.default_rng(1)
    ships = [(int(o), float(rng.uniform(0, 2 * np.pi))) for o in rng.integers(0, model.n_orbits, 25)]
    cnt = sum(model.mask_counts(o, ph) for o, ph in ships)
    fast = np.mean((np.clip(cnt, 0, 1) - udp.target_signal) ** 2)
    _, n, exact = udp.fitness(model.to_x(ships), postprocess=True)
    assert n == 25 and abs(fast - exact) < 1e-9


def test_x_roundtrip(model):
    ships = [(3, 1.0), (3, 2.0), (250, 0.5), (700, 6.0)]
    back = model.from_x(model.to_x(ships))
    assert sorted(back) == sorted(ships)


def test_candidate_cost_equals_error_change(model):
    """Kostoja e kandidatit (prefiks-shuma) = ndryshimi real i gabimit kur shtohet një anije
    (kur kutitë e vetë anijes nuk mbivendosen mes tyre)."""
    rng = np.random.default_rng(2)
    cnt = np.zeros(model.T, dtype=np.int16)
    for o in rng.integers(0, model.n_orbits, 10):
        cnt += model.mask_counts(int(o), float(rng.uniform(0, 2 * np.pi)))
    Wc = model.prefix_weights(cnt)
    cost, (o, ph) = model.best_rows(Wc, None, rng, 1.0)
    new = model.mask_counts(o, ph)
    assert new.max() <= 1, "kandidati më i mirë ka kuti të mbivendosura; ndrysho farën e testit"
    assert model.error(cnt + new) - model.error(cnt) == cost
