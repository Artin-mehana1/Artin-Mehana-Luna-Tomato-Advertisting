"""
Zgjidhësi: Iterated Local Search (ILS) me zëvendësim të anijeve ("ruin & recreate").

Problemi: zgjidh bashkësinë më të vogël të anijeve (orbitë + fazë) ashtu që gabimi
(MSE) të jetë <= 0.05. Greedy i pastër ngec, sepse çdo anije shton edhe kuti të rreme
(përsëritjet periodike jashtë shkronjave) që nuk mund të hiqen më. Prandaj:

1. Ndërtim fillestar greedy (shto anijen që e ul më shumë gabimin).
2. Zbritje koordinative: për çdo anije, hiqe dhe ri-vendose në kandidatin më të mirë
   (të vlerësuar për të gjithë kandidatët me prefiks-shuma, O(1) për kuti).
3. Kur zgjidhja është e vlefshme, hiq anijen më pak të dobishme (K -> K-1) dhe vazhdo.
4. Kur ngec, bëj "shkundje" (hiq r anije të rastësishme, ri-vendosi) dhe pranoje
   vetëm nëse gabimi nuk keqësohet. Nëse ngec shumë, kthehu te zgjidhja më e mirë e vlefshme.
"""
import time
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from .model import FastModel


@dataclass
class State:
    model: FastModel
    cnt: np.ndarray = None
    ships: list = field(default_factory=list)  # [orb, ph, mask]
    orb_count: np.ndarray = None

    def __post_init__(self):
        if self.cnt is None:
            self.cnt = np.zeros(self.model.T, dtype=np.int16)
        if self.orb_count is None:
            self.orb_count = np.zeros(self.model.n_orbits, dtype=np.int32)

    @property
    def K(self):
        return len(self.ships)

    def err(self):
        return self.model.error(self.cnt)

    def full_mask(self):
        return (self.orb_count >= self.model.max_per_orbit).astype(np.int32) if np.any(
            self.orb_count >= self.model.max_per_orbit) else None

    def add(self, orb, ph, mask=None):
        mask = self.model.mask_counts(orb, ph) if mask is None else mask
        self.cnt += mask
        self.ships.append([orb, ph, mask])
        self.orb_count[orb] += 1

    def pop(self, i):
        orb, ph, mask = self.ships.pop(i)
        self.cnt -= mask
        self.orb_count[orb] -= 1
        return orb, ph, mask

    def snapshot(self):
        return self.cnt.copy(), [list(s) for s in self.ships], self.orb_count.copy()

    def restore(self, snap):
        self.cnt = snap[0].copy()
        self.ships = [list(s) for s in snap[1]]
        self.orb_count = snap[2].copy()

    def pairs(self):
        return [(s[0], s[1]) for s in self.ships]


def best_insert(st, rng, frac, forbidden=None, explore_window=0):
    Wc = st.model.prefix_weights(st.cnt)
    return st.model.best_rows(Wc, st.full_mask(), rng, frac, forbidden, explore_window)


def descend(st, rng, frac, deadline, max_passes=20):
    """Zbritje koordinative: ri-vendos çdo anije në kandidatin më të mirë; monoton në gabim."""
    m = st.model
    for _ in range(max_passes):
        improved = False
        for i in rng.permutation(st.K):
            if time.time() > deadline:
                return
            e_old = st.err()
            orb, ph, mask = st.pop(int(i))
            cost, cand = best_insert(st, rng, frac)
            new_mask = m.mask_counts(*cand)
            e_new = m.error(st.cnt + new_mask)
            if e_new < e_old or (e_new == e_old and rng.random() < 0.3 and cand != (orb, ph)):
                st.add(cand[0], cand[1], new_mask)
                improved |= e_new < e_old
            else:
                st.add(orb, ph, mask)
        if not improved:
            return


def least_harmful(st, rng, top_k=8):
    errs = [st.model.error(st.cnt - s[2]) for s in st.ships]
    order = np.argsort(errs)
    pool = order[:min(top_k, len(order))]
    i = int(rng.choice(pool))
    return i, errs[i]


def kick(st, rng, frac, r, explore_window=8):
    removed = 0
    forbidden = set()
    for _ in range(min(r, st.K)):
        orb, phase, _ = st.pop(int(rng.integers(st.K)))
        forbidden.add((int(orb), round(float(phase), 9)))
        removed += 1
    for _ in range(removed):
        forbidden.update((int(orb), round(float(phase), 9)) for orb, phase in st.pairs())
        _, cand = best_insert(st, rng, frac, forbidden,
                              explore_window=int(rng.integers(2, explore_window + 1)))
        if cand is None:
            _, cand = best_insert(st, rng, frac)
        st.add(*cand)


def optimize(model, time_budget=300.0, seed=0, frac=0.35, stall_limit=40, verbose=True, collector=None):
    """Kthen (ships, info). `ships` = listë (orb, ph) e zgjidhjes më të mirë të vlefshme."""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    deadline = t0 + time_budget
    limit = model.limit
    log = (lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)) if verbose else (lambda *a: None)

    st = State(model)
    best = None  # (K, ships, err)

    # Reuse the repository's verified incumbent when available. This avoids
    # spending the entire budget rediscovering a feasible starting point.
    incumbent_path = Path(__file__).resolve().parents[2] / "solutions" / "best_x.json"
    try:
        from .io import load_solution

        incumbent_x, _ = load_solution(incumbent_path)
        incumbent = model.from_x(incumbent_x)
        candidate = State(model)
        for orb, phase in incumbent:
            candidate.add(orb, phase)
        if candidate.K and candidate.err() <= limit and np.all(candidate.orb_count <= model.max_per_orbit):
            st = candidate
            best = (st.K, st.pairs(), st.err())
            log(f"nisje nga zgjidhja e ruajtur: K={st.K}, gabim={st.err()}")
    except (OSError, ValueError, KeyError, TypeError, IndexError, UnicodeError):
        pass

    if best is None:
        # 1) greedy fillestar
        while True:
            cost, cand = best_insert(st, rng, 1.0)
            if cost >= 0:
                break
            st.add(*cand)
        log(f"greedy: K={st.K} gabim={st.err()} (kufiri {limit})")

    stall, cur_err = 0, None
    drop_depth = 1
    history = []
    collect_limit = limit + max(10, model.T // 100)
    while time.time() < deadline:
        descend(st, rng, frac, deadline)
        e = st.err()
        if collector is not None and e <= collect_limit:
            collector.update(st.pairs())
        if e <= limit:
            if best is None or st.K < best[0]:
                best = (st.K, st.pairs(), e)
                drop_depth = 1
                history.append((time.time() - t0, st.K, e))
                log(f"E VLEFSHME: K={st.K} gabim={e}")
            if st.K <= 1:
                break
            # Randomize among near-best deletions so parallel runs explore
            # different 30-ship neighborhoods instead of repeating one path.
            i, _ = least_harmful(st, rng)
            st.pop(i)
            stall, cur_err = 0, None
            continue

        # i pavlefshëm: ILS me shkundje
        cur_err = e if cur_err is None else min(cur_err, e)
        snap = st.snapshot()
        base = st.err()
        while time.time() < deadline and stall < stall_limit:
            kick(st, rng, frac, int(rng.integers(1, min(6, st.K) + 1)))
            descend(st, rng, frac, deadline, max_passes=3)
            e2 = st.err()
            if collector is not None and e2 <= collect_limit:
                collector.update(st.pairs())
            if e2 <= limit:
                break
            if e2 < base:
                base, snap, stall = e2, st.snapshot(), 0
                if verbose and base < cur_err:
                    cur_err = base
                    log(f"  K={st.K} gabim -> {base}")
            elif rng.random() < np.exp((base - e2) / 4.0):
                # Simulated-annealing step: keep a slightly worse state for
                # the next shake, while preserving `snap` as the best state.
                stall += 1
            else:
                st.restore(snap)
                stall += 1
        if st.err() <= limit:
            continue
        if stall >= stall_limit:
            stall = 0
            if best is None:  # asnjë zgjidhje e vlefshme akoma -> shto një anije
                st.restore(snap)
                _, cand = best_insert(st, rng, 1.0)
                st.add(*cand)
                log(f"shtoj anije: K={st.K}")
            else:  # riniso nga më e mira e vlefshme, hiq një anije të rastësishme
                st = State(model)
                for o, ph in best[1]:
                    st.add(o, ph)
                # If a fleet size is hard to make feasible, also search
                # deeper cardinalities instead of restarting at K-1 forever.
                remove_count = min(drop_depth, st.K - 1)
                for _ in range(remove_count):
                    st.pop(int(rng.integers(st.K)))
                drop_depth = min(drop_depth + 1, max(1, best[0] - 1))
                cur_err = None
                log(f"riniset nga K={best[0]}, provoj K={st.K} (heq {remove_count})")

    info = {"seconds": time.time() - t0, "history": history,
            "feasible": best is not None}
    if best is None:
        return st.pairs(), {**info, "K": st.K, "err": st.err()}
    return best[1], {**info, "K": best[0], "err": best[2]}


def optimize_fixed_k(model, initial_ships, target_k, time_budget=300.0, seed=0,
                     frac=0.35, stall_limit=20, verbose=True, start_offset=0,
                     collector=None):
    """Search for a feasible fleet with exactly ``target_k`` ships.

    The best subsets of the supplied incumbent are tried first, followed by
    tabu ruin-and-recreate moves with simulated-annealing acceptance.
    """
    ships = list(initial_ships)
    if not 1 <= target_k <= len(ships):
        raise ValueError("target_k must be between 1 and len(initial_ships)")

    rng = np.random.default_rng(seed)
    t0 = time.time()
    deadline = t0 + time_budget
    masks = [model.mask_counts(o, phase) for o, phase in ships]
    candidates = []
    for keep in combinations(range(len(ships)), target_k):
        counts = np.zeros(model.T, dtype=np.int32)
        for i in keep:
            counts += masks[i]
        candidates.append((model.error(counts), keep))
    candidates.sort(key=lambda item: item[0])
    log = (lambda *a: print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)) if verbose else (lambda *a: None)
    best_error = float("inf")
    best_ships = []
    attempt = 0
    collect_limit = model.limit + max(50, model.T // 30)

    while time.time() < deadline:
        # Systematically visit each low-error deletion set once, then diversify.
        if attempt < min(len(candidates), 100):
            candidate_index = (attempt + start_offset) % min(len(candidates), 100)
            _, keep = candidates[candidate_index]
        else:
            _, keep = candidates[int(rng.integers(0, min(len(candidates), 100)))]
        st = State(model)
        for i in keep:
            st.add(*ships[i])

        descend(st, rng, frac, deadline)
        error = st.err()
        if collector is not None and error <= collect_limit and len(collector) < 5000:
            collector.update(st.pairs())
        if error < best_error:
            best_error = error
            best_ships = st.pairs()
        if error <= model.limit:
            return st.pairs(), {"seconds": time.time() - t0, "feasible": True,
                                "K": st.K, "err": error, "attempts": attempt + 1}

        snap, base, stall = st.snapshot(), error, 0
        while time.time() < deadline and stall < stall_limit:
            kick(st, rng, frac, int(rng.integers(2, min(13, st.K) + 1)), explore_window=20)
            descend(st, rng, frac, deadline, max_passes=8)
            error = st.err()
            if collector is not None and error <= collect_limit and len(collector) < 5000:
                collector.update(st.pairs())
            if error < best_error:
                best_error = error
                best_ships = st.pairs()
            if error <= model.limit:
                return st.pairs(), {"seconds": time.time() - t0, "feasible": True,
                                    "K": st.K, "err": error, "attempts": attempt + 1}
            if error < base:
                snap, base, stall = st.snapshot(), error, 0
            elif rng.random() < np.exp((base - error) / 4.0):
                stall += 1
            else:
                st.restore(snap)
                stall += 1
        attempt += 1
        log(f"K={target_k}, tentativa={attempt}, gabimi më i mirë={best_error}")

    if not best_ships:
        best_error, keep = candidates[start_offset % len(candidates)]
        best_ships = [ships[i] for i in keep]
    return best_ships, {"seconds": time.time() - t0, "feasible": False,
                        "K": target_k, "err": int(best_error), "attempts": attempt}


def optimize_genetic_fixed_k(model, initial_ships, target_k, time_budget=300.0,
                             seed=0, population_size=16, frac=1.0,
                             collector=None, verbose=False):
    """Memetic search for a fixed fleet size using crossover and ruin/recreate."""
    ships = list(initial_ships)
    if not 1 <= target_k <= len(ships):
        raise ValueError("target_k must be between 1 and len(initial_ships)")
    rng = np.random.default_rng(seed)
    t0 = time.time()
    deadline = t0 + time_budget
    masks = [model.mask_counts(o, phase) for o, phase in ships]
    scored_subsets = []
    for keep in combinations(range(len(ships)), target_k):
        counts = np.zeros(model.T, dtype=np.int32)
        for i in keep:
            counts += masks[i]
        scored_subsets.append((model.error(counts), keep))
    scored_subsets.sort(key=lambda pair: pair[0])

    population = []
    seen = set()
    best_error, best_ships = float("inf"), []
    collect_limit = model.limit + max(50, model.T // 30)

    def signature(pairs):
        return tuple(sorted((int(o), round(float(p), 8)) for o, p in pairs))

    def register(st):
        nonlocal best_error, best_ships
        error = st.err()
        pairs = st.pairs()
        if error < best_error:
            best_error, best_ships = error, pairs
        if collector is not None and error <= collect_limit and len(collector) < 5000:
            collector.update(pairs)
        if error <= model.limit:
            return error, pairs, True
        key = signature(pairs)
        if key not in seen:
            seen.add(key)
            population.append((error, pairs))
            population.sort(key=lambda item: item[0])
            del population[population_size:]
        return error, pairs, False

    # Seed with the best deletion sets and a random spread across the rest.
    seed_count = min(len(scored_subsets), population_size)
    selected = list(range(min(seed_count // 2, len(scored_subsets))))
    if seed_count > len(selected):
        tail = np.arange(len(selected), len(scored_subsets))
        selected.extend(int(i) for i in rng.choice(tail, size=seed_count - len(selected), replace=False))
    for idx in selected:
        if time.time() >= deadline:
            break
        _, keep = scored_subsets[idx]
        st = State(model)
        for i in keep:
            st.add(*ships[i])
        descend(st, rng, frac, deadline, max_passes=2)
        _, _, feasible = register(st)
        if feasible:
            return st.pairs(), {"seconds": time.time() - t0, "feasible": True,
                                "K": target_k, "err": st.err(), "generations": 0}

    generation = 0
    while time.time() < deadline and population:
        generation += 1
        parent_count = min(len(population), max(4, population_size // 2))
        a = population[int(rng.integers(parent_count))][1]
        b = population[int(rng.integers(parent_count))][1]
        genes = list(set(a) | set(b))
        rng.shuffle(genes)
        chosen = []
        orbit_counts = np.zeros(model.n_orbits, dtype=np.int16)
        for gene in genes:
            if len(chosen) >= target_k:
                break
            if orbit_counts[gene[0]] < model.max_per_orbit and rng.random() < 0.65:
                chosen.append(gene)
                orbit_counts[gene[0]] += 1
        st = State(model)
        for orb, phase in chosen:
            st.add(orb, phase)
        while st.K < target_k:
            blocked = {(int(o), round(float(p), 9)) for o, p in st.pairs()}
            _, candidate = best_insert(st, rng, frac, blocked,
                                       explore_window=int(rng.integers(4, 21)))
            if candidate is None:
                _, candidate = best_insert(st, rng, frac)
            st.add(*candidate)
        kick(st, rng, frac, int(rng.integers(2, min(13, st.K) + 1)), explore_window=20)
        descend(st, rng, frac, deadline, max_passes=8)
        error, _, feasible = register(st)
        if feasible:
            return st.pairs(), {"seconds": time.time() - t0, "feasible": True,
                                "K": target_k, "err": error, "generations": generation}
        if verbose and generation % 10 == 0:
            print(f"generation={generation} best_error={best_error} pool={len(population)}", flush=True)

    return best_ships, {"seconds": time.time() - t0, "feasible": False,
                        "K": target_k, "err": int(best_error), "generations": generation}
