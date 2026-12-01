# Algoritmi dhe analiza

## 1. Formulimi
Çdo anije është një çift `(orbitë o, fazë φ)`. Zgjedhim një multibashkësi anijesh (maks. 5 për orbitë)
që minimizon numrin e anijeve me kusht `MSE ≤ 0.05`.

Shënojmë `T = 2710` kampione, `W = 10` kampione gjerësia e një kutie dhe `E = ⌊0.05·T⌋ = 135` numrin maksimal
të kampioneve të gabuara. Sinjali objektiv është **binar** dhe çdo segment Morse fillon dhe mbaron në shumëfisha të
`W`, ndaj mund ta shohim si 271 "qeliza" me gjerësi `W`, nga të cilat **126 janë ON** (1260 kampione).
Sepse sinjali i rindërtuar pritet në `[0,1]`, kuti të mbivendosura nuk e rrisin gabimin (OR logjik), prandaj:

> gabimi = numri i kampioneve ku (mbuluar) ≠ (objektiv)

Kjo ngjan me një variant të **set cover** me kosto për mbulim të rremë: çdo anije mbulon një bashkësi
kampionesh (trenat e saj periodikë të kutive) dhe duam sa më pak bashkësi që mbulojnë qelizat ON pa
mbuluar më shumë se 135 kampione OFF. Set cover është NP-i vështirë në përgjithësi; për këtë instancë të
fiksuar nuk kemi provë të vështirësisë, por hapësira e kërkimit (779 orbita × 5 anije × faza të vazhdueshme)
është shumë e madhe për kërkim shteruës.

## 2. Modeli i shpejtë (`src/lta/model.py`)
Duke u nisur nga `_build_occultation_matrix` të UDP-së, një anije jep:

* DRO: një tren kutish me qendra `c₁ + k·p₁`, `c₁ = (1 − φ/2π)·p₁`;
* Lyapunov/Axial: dy trena, `c₁` si më sipër dhe `c₂ = (φ + π)·p₂`, me periudha `p₁, p₂` (në kampione).

Një kuti me qendër `c` mbulon kampionet `j` me `|j − c| < W/2`, pra `j = ⌊c − W/2⌋ + 1, …, +W − 1`.
Ky model përputhet saktësisht me `udp.fitness` (testet në `tests/test_model.py`).

**Kandidatët.** Meqë kutia ka gjerësi të barabartë me një qelizë, një kuti e përputhur me një qelizë ON mbulon
saktësisht atë qelizë. Për çdo orbitë ndërtojmë fazat që përputhin:

* kutinë 1 me secilën nga 126 qelizat ON (1 fazë për qelizë);
* kutinë 2 (vetëm Lyapunov/Axial) me secilën qelizë ON: `φ = x/p₂ + j − π` për çdo `j` të plotë me `φ ∈ [0, 2π)`
  (≈ 6 vlera, sepse `φ` kalon 2π periudha të kutisë 2).

Gjithsej **571 765 kandidatë** (anije+fazë), të cilët paraqiten si fillime kutish në matrica sipas formës.

**Vlerësimi i të gjithë kandidatëve në O(1) për kuti.** Për gjendjen aktuale (numri i kutive që mbulojnë çdo
kampion), kostoja e shtimit të një kutie është shuma e peshave `w_i` mbi kampionet e saj, ku
`w_i = 0` (tashmë i mbuluar), `−1` (ON dhe i pambuluar: gabimi ulet), `+1` (OFF dhe i pambuluar: gabimi rritet).
Me prefiks-shuma `Wc`, shuma e një kutie është `Wc[s+W] − Wc[s]`. Kështu vlerësimi i të gjithë kandidatëve kushton
rreth 24 ms (≈ 5·10⁶ kuti), pavarësisht nga `W`.

## 3. Pse greedy i pastër dështon
Greedy shton anijen që e ul më shumë gabimin. Por mbulimi vetëm rritet: çdo anije me periudhë të shkurtër shton
edhe kuti **të rreme** (përsëritjet periodike që bien mbi qeliza OFF) dhe këto nuk mund të hiqen më. Në praktikë
greedy ndalon me 45 anije dhe gabim 300 > 135 (e pavlefshme), dhe shtimi i anijeve nuk e rregullon.

## 4. Iterated Local Search me zëvendësim (`src/lta/solver.py`)
1. **Ndërtim fillestar:** greedy deri sa asnjë kandidat nuk e ul gabimin.
2. **Zbritje koordinative:** për çdo anije (rend i rastësishëm) hiqe, vlerëso kandidatët (një nënbashkësi rastësore
   `frac` e tyre për shpejtësi) dhe vendos kandidatin që jep gabimin më të vogël; pranohet vetëm nëse gabimi
   nuk keqësohet (lëvizje anësore me probabilitet 0.3 për të dalë nga plato).
3. **Zvogëlim i K:** kur `gabim ≤ 135`, ruaj zgjidhjen dhe hiq anijen më pak të dobishme (K → K−1).
4. **Shkundje (ruin & recreate):** kur ngec, hiq 1–3 anije të rastësishme dhe ri-vendosi me kandidatët më të mirë; pranohet
   vetëm nëse gabimi përmirësohet, përndryshe kthehu në gjendjen e mëparshme.
5. **Rinisje:** pas `stall_limit` shkundjesh pa përmirësim kthehu te zgjidhja më e mirë e vlefshme dhe provo një anije më pak
   (ose, nëse s'ka ende zgjidhje të vlefshme, shto një anije).
6. **Pas-përpunim:** me vlerësuesin e saktë të UDP, provo të heqësh çdo anije një nga një.

**Kompleksiteti.** Një hap i zbritjes kushton `O(C·b·frac)` ku `C = 571 765` kandidatë dhe `b` numri mesatar i kutive
për kandidat, plus `O(T)` për përditësimin e gjendjes (`np.cumsum`, `bincount`). Një kalim i plotë mbi `K` anije kushton
rreth `K·(0.35·24 ms)`.

## 5. Kufizimet
* Kandidatët përputhen vetëm me qelizat (zhvendosje 0). Kuti të zhvendosura pjesërisht brenda një vize (5 qeliza) mund të
  ishin të dobishme, por zgjerojnë shumë hapësirën e kandidatëve; nuk janë përfshirë.
* ILS është heuristikë: nuk jep garanci optimaliteti. Rezultatet varen nga fara dhe koha.
* Leaderboard-i zyrtar ka rezultate më të mira (28 anije) se ky zgjidhës; shih `README.md` për numrat tanë.
