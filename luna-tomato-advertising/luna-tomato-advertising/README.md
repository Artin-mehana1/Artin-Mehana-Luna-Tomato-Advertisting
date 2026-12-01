# Luna Tomato Advertising — SpOC 4 (Tie-breaker)

Zgjidhje në Python e problemit **Luna Tomato Advertising** nga *Space Optimisation Competition 4*
(ESA Advanced Concepts Team, GECCO 2026). Projekt për lëndën *Dizajni dhe analiza e algoritmeve*.

**Problemi:** me anë të okultimeve Tokë–Hënë, zgjidh sa më pak anije (orbitë + fazë) nga familjet
DRO, Lyapunov dhe Axial, që të rindërtojnë sinjalin Morse të mesazhit `"Tomatoes for sale"` me
`MSE ≤ 0.05`. Vektori i vendimit ka 4674 dimensione; objektivi është numri i anijeve (minimizim).

* Faqja e problemit: <https://optimize.esa.int/challenge/spoc-4-luna-tomato-advertising/p/tie-breaker>
* Përshkrimi i plotë (në shqip): [`docs/problem_description.md`](docs/problem_description.md)
* Algoritmi dhe analiza: [`docs/algorithm.md`](docs/algorithm.md)

## Rezultati

| | |
|---|---|
| Anije në zgjidhjen më të mirë | **39** (3 DRO, 27 Lyapunov, 9 Axial; 34 orbita të ndryshme) |
| MSE | 0.0498 (pragu 0.05) → **e vlefshme** sipas `udp.fitness` zyrtare |
| Koha | 2 fara × 540 s (2 bërthama CPU); fara 1 → 40 anije, fara 2 → 39 anije |
| Zgjidhja | [`solutions/best_x.json`](solutions/best_x.json) |
| Vizualizimi | [`results/signal.png`](results/signal.png) |

Për krahasim, leaderboard-i zyrtar që pamë (nëntor 2026) kishte rezultatin më të mirë **28** anije, dhe vendet 5–10 me
32, 34, 35, 36, 37 dhe 42. Zgjidhja jonë me 39 anije është pra një rezultat i mesëm, jo i kreut. Rezultatet e ekzekutimeve varen nga fara dhe koha;
më shumë kohë ose fara mund ta përmirësojnë (shih "Përmirësime të mundshme").

![sinjali](results/signal.png)

## Struktura e repos

```
luna-tomato-advertising/
├── README.md
├── requirements.txt
├── data/spoc4/cmc/            databazat e orbitave (nga esa/SpOC4): db_dro.txt, db_lyap.txt, db_axial.txt
├── docs/
│   ├── problem_description.md   përshkrimi i problemit
│   └── algorithm.md             modeli, algoritmi, kompleksiteti, kufizimet
├── src/lta/
│   ├── official_udp.py          vlerësuesi zyrtar i ESA-s (kopje e pandryshuar nga lta_udp.py)
│   ├── model.py                 modeli i shpejtë i sinjalit + kandidatët (anije, fazë)
│   ├── solver.py                Iterated Local Search me zëvendësim anijesh
│   ├── io.py                    ruajtja/leximi i zgjidhjeve, vlerësimi
│   └── _heyoka_stub.py          zëvendësues i `heyoka` kur nuk është i instaluar
├── scripts/
│   ├── solve.py                 ekzekuton zgjidhësin (disa fara në paralel)
│   ├── evaluate.py              vlerëson një zgjidhje JSON me udp.fitness
│   ├── plot_solution.py         grafik: objektiv vs. i rindërtuar vs. gabim
│   └── make_submission.py       përgatit skedarin e dorëzimit për Optimize
├── solutions/                   best_x.json (zgjidhja më e mirë), my_submission.json
├── results/                     signal.png, last_run.json
└── tests/                       testet me pytest
```

## Si të ekzekutohet

```bash
python -m venv .venv && source .venv/bin/activate     # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt

python scripts/evaluate.py solutions/best_x.json      # verifiko zgjidhjen e ruajtur
python scripts/solve.py --time 600 --seeds 0 1 --workers 2   # kërko zgjidhje (ruan vetëm nëse është më e mirë)
python scripts/plot_solution.py                       # results/signal.png
python scripts/make_submission.py                     # solutions/my_submission.json
python -m pytest -q                                   # teste (~90 s; përfshin një provë të shpejtë të zgjidhësit)
```

**Për `heyoka`:** `official_udp.py` e importon `heyoka`, por e përdor vetëm për integrimin numerik të orbitave
(`propagate_orbit`, `plot_orbits`), jo për `fitness`. Nëse `heyoka` nuk është i instaluar, `lta/__init__.py`
vendos një stub, ndaj gjithçka për vlerësim dhe optimizim punon pa të. Për `plot_orbits` instalo `pip install heyoka`.

**Dorëzimi në Optimize:** nëse ke skedarin `_submission_helper.py` nga ESA dhe kredencialet, `make_submission.py` e përdor.
Përndryshe shkruan JSON me vektorin e vendimit (`decision_vector`) që e ngarkon manualisht në faqen e problemit.
Formati i këtij JSON-i është i ngjashëm, por jo i garantuar të jetë identik me atë të helper-it zyrtar.
Afati zyrtar i garës (30 qershor 2026) ka kaluar: dorëzimet pranohen ende, por nuk numërohen.

## Shkurt për algoritmin

1. **Model i shpejtë:** çdo anije jep 1 (DRO) ose 2 (Lyapunov/Axial) trena kutish periodike me gjerësi 10 kampione.
   Modeli përputhet saktësisht me `udp.fitness` (testuar).
2. **572 mijë kandidatë** (anije+fazë) ku një kuti përputhet me një qelizë ON të Morse; kostoja e shtimit të secilit
   vlerësohet me prefiks-shuma në ~24 ms për të gjithë.
3. **Greedy ngec** (45 anije, gabim 300 > 135), sepse kutitë e rreme nuk hiqen më. Prandaj përdorim
   **Iterated Local Search**: zbritje koordinative (hiq dhe ri-vendos çdo anije), shkundje (ruin & recreate),
   zvogëlim i K sa herë që zgjidhja është e vlefshme, dhe rinisje nga zgjidhja më e mirë.

Detajet: [`docs/algorithm.md`](docs/algorithm.md).

## Përmirësime të mundshme
* Kandidatë me zhvendosje pjesërisht brenda viza (5 qeliza) — sot përdoren vetëm kuti të përputhura me qelizën.
* Më shumë kohë/fara; algoritme të tjera (simulated annealing, CMA-ES mbi fazat e vazhdueshme me numër fiks anijesh).
* Kodim në C/Numba për shpejtësi më të madhe të lëvizjeve.

## Të drejtat
`src/lta/official_udp.py` dhe skedarët `data/spoc4/cmc/*.txt` janë nga repo zyrtare
[esa/SpOC4](https://github.com/esa/SpOC4) (licencë GPL-3.0) dhe janë të pandryshuar. Kodi tjetër është i autorit të projektit;
zgjidh një licencë përpara publikimit nëse dëshiron.
