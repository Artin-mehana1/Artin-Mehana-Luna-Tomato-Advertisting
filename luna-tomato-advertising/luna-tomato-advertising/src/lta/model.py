"""
Modeli i shpejtë i sinjalit të okultimeve.

Pasqyron saktësisht formulat e `udp._build_occultation_matrix`, por në vend të vlerësimit
me funksione Heaviside për çdo anije, përdor faktin që çdo anije jep një tren kutish
periodike me gjerësi W kampione:

    DRO            : 1 tren, qendra c1 = (1 - ph/2pi) * p1
    Lyapunov/Axial : 2 trena, c1 = (1 - ph/2pi) * p1  dhe  c2 = (ph + pi) * p2

ku p1, p2 janë periudhat (në kampione) të okultimeve. Një kuti me qendër c mbulon
kampionet j me |j - c| < W/2, pra j = floor(c - W/2) + 1 ... + W - 1.

Sinjali objektiv është binar dhe çdo segment fillon/mbaron në shumëfisha të W
("qeliza" Morse), ndaj fazat kandidate zgjidhen që një kuti të përputhet me një qelizë ON.
"""
from dataclasses import dataclass

import numpy as np

TWO_PI = 2.0 * np.pi


@dataclass
class Group:
    """Kandidatë (anije+fazë) me të njëjtën formë të matricës së kutive."""

    a1: np.ndarray  # indekset e fillimit të kutive të trenit 1 (të zhvendosura me +W)
    b1: np.ndarray  # a1 + W
    a2: np.ndarray | None
    b2: np.ndarray | None
    orb: np.ndarray  # indeksi i orbitës (= indeksi global gidx)
    ph: np.ndarray  # faza kandidate

    @property
    def n(self):
        return self.a1.shape[0]


class FastModel:
    def __init__(self, udp, pool="aligned", off_max=5, on_min=25, phase_refine=1.0):
        """pool: "aligned" (kuti të përputhura me qelizat), "clean" (të gjitha fazat me rezolucion ~1 kampion,
        të filtruara: <= off_max kampione OFF të mbuluar dhe >= on_min kampione ON të mbuluar) ose "both"."""
        if phase_refine < 1.0:
            raise ValueError("phase_refine must be at least 1")
        self.pool, self.off_max, self.on_min = pool, off_max, on_min
        self.phase_refine = float(phase_refine)
        self.udp = udp
        self.T = len(udp.t)
        self.dt_nd = udp.dt * 86400.0 / udp.TU
        self.W = int(round(udp.width * 86400.0 / udp.TU / self.dt_nd))
        self.target = udp.target_signal > 0.5
        self.limit = int(np.floor(udp.mse_thresh * self.T + 1e-9))  # gabimi maks. në kampione
        self.max_per_orbit = udp.max_per_orbit
        self.n_orbits = udp.num_orbits
        self._build_orbits()
        self._build_cells()
        tg = self.target.astype(np.int32)
        self._p_on = np.concatenate([[0], np.cumsum(tg)])
        self._p_off = np.concatenate([[0], np.cumsum(1 - tg)])
        self._build_candidates()

    # ------------------------------------------------------------------ orbitat
    def _build_orbits(self):
        u, dt = self.udp, self.dt_nd
        orbs = []
        for i in range(u.num_dro):
            orbs.append((0, i, 1.0 / u.frequencies_dro[i] / dt, None))
        n = u.num_lyap
        for i in range(n):
            orbs.append((1, u.num_dro + i,
                         1.0 / u.frequencies_lyap[i] / dt, 1.0 / u.frequencies_lyap[n + i] / dt))
        n = u.num_axial
        for i in range(n):
            orbs.append((2, u.num_dro + u.num_lyap + i,
                         1.0 / u.frequencies_axial[i] / dt, 1.0 / u.frequencies_axial[n + i] / dt))
        # (familja, indeksi global, p1, p2)
        self.orbits = orbs
        assert len(orbs) == self.n_orbits

    def _build_cells(self):
        W, T = self.W, self.T
        n_cells = T // W
        blocks = self.target[: n_cells * W].reshape(n_cells, W)
        assert np.all(blocks.any(1) == blocks.all(1)), "sinjali nuk është konstant brenda qelizave"
        self.cell_on = blocks.all(1)
        self.cell_x = np.nonzero(self.cell_on)[0] * W + (W - 1) / 2.0  # qendrat e qelizave ON

    # ------------------------------------------------------------------ kutitë
    def _starts(self, c, p):
        """Fillimet e kutive (kampione) për qendrat `c` dhe periudhën `p`; formë [S, K]."""
        K = int(np.ceil((self.T + self.W) / p)) + 2
        c0 = np.mod(c, p)
        cen = c0[:, None] + np.arange(-1, K - 1)[None, :] * p
        st = np.floor(cen - self.W / 2.0).astype(np.int64) + 1
        return np.clip(st, -self.W, self.T).astype(np.int32)

    def _centers(self, orb, ph):
        _, _, p1, p2 = self.orbits[orb]
        c1 = (1.0 - ph / TWO_PI) * p1
        c2 = None if p2 is None else (ph + np.pi) * p2
        return c1, c2

    def mask_counts(self, orb, ph):
        """Numri i kutive që mbulojnë çdo kampion, për një anije (orb, ph)."""
        T, W = self.T, self.W
        _, _, p1, p2 = self.orbits[orb]
        c1, c2 = self._centers(orb, np.array([float(ph)]))
        diff = np.zeros(T + 1, dtype=np.int32)
        for c, p in ((c1, p1), (c2, p2)):
            if c is None:
                continue
            st = self._starts(c, p)[0]
            s = np.clip(st, 0, T)
            e = np.clip(st + W, 0, T)
            diff += np.bincount(s, minlength=T + 1) - np.bincount(e, minlength=T + 1)
        return np.cumsum(diff)[:T].astype(np.int16)

    # ------------------------------------------------------------------ kandidatët
    def _aligned_phases(self, p1, p2):
        x = self.cell_x
        ph1 = np.mod(TWO_PI * (1.0 - np.mod(x, p1) / p1), TWO_PI)
        if p2 is None:
            return ph1
        out = [ph1]
        base = x / p2 - np.pi  # c2 = (ph+pi)*p2 = x (mod p2)  =>  ph = x/p2 + j - pi
        for j in range(-2, 12):
            ph = base + j
            out.append(ph[(ph >= 0) & (ph < TWO_PI)])
        return np.concatenate(out)

    def _clean_phases(self, p1, p2):
        """Të gjitha fazat (hap ~1 kampion për kutinë më të shpejtë) me pak kuti të rreme dhe shumë të sakta."""
        T, W = self.T, self.W
        n = int(np.ceil(p1)) * 2 if p2 is None else int(np.ceil(TWO_PI * max(p2, p1 / TWO_PI)))
        n = int(np.ceil(n * self.phase_refine))
        ph = np.linspace(0.0, TWO_PI, n, endpoint=False)
        on = off = 0
        for c, p in ((1.0 - ph / TWO_PI) * p1, p1), (None if p2 is None else (ph + np.pi) * p2, p2):
            if c is None:
                continue
            st = self._starts(c, p)
            s_, e_ = np.clip(st, 0, T), np.clip(st + W, 0, T)
            on = on + (self._p_on[e_] - self._p_on[s_]).sum(1)
            off = off + (self._p_off[e_] - self._p_off[s_]).sum(1)
        return ph[(off <= self.off_max) & (on >= self.on_min)]

    def _build_candidates(self):
        W = self.W
        buckets = {}
        for o, (fam, g, p1, p2) in enumerate(self.orbits):
            parts = []
            if self.pool in ("aligned", "both"):
                parts.append(self._aligned_phases(p1, p2))
            if self.pool in ("clean", "both"):
                parts.append(self._clean_phases(p1, p2))
            ph = np.concatenate(parts)
            if len(ph) == 0:
                continue
            s1 = self._starts((1.0 - ph / TWO_PI) * p1, p1)
            s2 = None if p2 is None else self._starts((ph + np.pi) * p2, p2)
            key = (s1.shape[1], 0 if s2 is None else s2.shape[1])
            d = buckets.setdefault(key, {"s1": [], "s2": [], "orb": [], "ph": []})
            d["s1"].append(s1)
            if s2 is not None:
                d["s2"].append(s2)
            d["orb"].append(np.full(len(ph), o, dtype=np.int32))
            d["ph"].append(ph)
        self.groups = []
        for d in buckets.values():
            a1 = np.concatenate(d["s1"]) + W
            a2 = np.concatenate(d["s2"]) + W if d["s2"] else None
            self.groups.append(Group(a1, a1 + W, a2, None if a2 is None else a2 + W,
                                     np.concatenate(d["orb"]), np.concatenate(d["ph"])))
        self.n_candidates = sum(g.n for g in self.groups)

    # ------------------------------------------------------------------ vlerësim
    def prefix_weights(self, cnt):
        """Prefiks-shumat e peshave: w=0 nëse kampioni është i mbuluar, -1 nëse ON, +1 nëse OFF."""
        w = np.where(cnt > 0, 0, np.where(self.target, -1, 1)).astype(np.int32)
        pad = np.zeros(self.T + 2 * self.W, dtype=np.int32)
        pad[self.W: self.W + self.T] = w
        return np.concatenate([[0], np.cumsum(pad)]).astype(np.int32)

    def best_rows(self, Wc, full, rng, frac=1.0, forbidden=None, explore_window=0):
        """Kandidati me kosto më të vogël (ndryshimi i gabimit nëse shtohet) në një nënbashkësi rastësore."""
        best_c, best = np.inf, None
        near_best = []
        for gr in self.groups:
            n = gr.n
            if frac < 1.0:
                m = max(1, int(n * frac))
                s = int(rng.integers(0, n - m + 1))
                sl = slice(s, s + m)
            else:
                s, sl = 0, slice(0, n)
            cost = (Wc[gr.b1[sl]] - Wc[gr.a1[sl]]).sum(1)
            if gr.a2 is not None:
                cost = cost + (Wc[gr.b2[sl]] - Wc[gr.a2[sl]]).sum(1)
            if full is not None:
                cost = cost + 10 ** 6 * full[gr.orb[sl]]
            if forbidden:
                cost = cost.astype(np.float64, copy=False)
                blocked = np.zeros(len(cost), dtype=bool)
                for orb, phase in forbidden:
                    blocked |= (gr.orb[sl] == orb) & (np.abs(gr.ph[sl] - phase) <= 1e-9)
                cost[blocked] = np.inf
            if not np.any(np.isfinite(cost)):
                continue
            if explore_window > 0:
                local_best = float(np.min(cost))
                js = np.flatnonzero(cost <= local_best + explore_window)
                if len(js) > 32:
                    js = rng.choice(js, size=32, replace=False)
                near_best.extend((float(cost[j]), int(gr.orb[s + j]), float(gr.ph[s + j])) for j in js)
            else:
                j = int(np.argmin(cost))
                if cost[j] < best_c:
                    best_c, best = int(cost[j]), (int(gr.orb[s + j]), float(gr.ph[s + j]))
        if explore_window > 0 and near_best:
            global_best = min(item[0] for item in near_best)
            choices = [item for item in near_best if item[0] <= global_best + explore_window]
            value, orb, phase = choices[int(rng.integers(len(choices)))]
            return value, (orb, phase)
        return best_c, best

    def error(self, cnt):
        return int(np.count_nonzero((cnt > 0) != self.target))

    # ------------------------------------------------------------------ x për UDP
    def to_x(self, ships):
        """ships: listë (orb, ph). Kthen vektorin x me gjatësi N + 5N."""
        N, M = self.n_orbits, self.max_per_orbit
        sel = np.zeros(N)
        phases = np.zeros(N * M)
        for o, ph in ships:
            g = self.orbits[o][1]
            phases[g * M + int(sel[g])] = ph
            sel[g] += 1
        return np.concatenate([sel, phases])

    def from_x(self, x):
        """Anasjellta e to_x: listë (orb, ph)."""
        x = np.asarray(x, dtype=float)
        N, M = self.n_orbits, self.max_per_orbit
        sel = np.maximum(np.round(x[:N]).astype(int), 0)
        return [(g, float(x[N + g * M + j])) for g in range(N) for j in range(sel[g])]
