# Përshkrimi i problemit — SpOC 4: Luna Tomato Advertising (Tie-breaker)

Burimi zyrtar: <https://optimize.esa.int/challenge/spoc-4-luna-tomato-advertising/About>
Repo zyrtare e garës: <https://github.com/esa/SpOC4> (folderi "Challenge 3 Luna Tomato Advertising").

**Identifikuesit:** challenge `spoc-4-luna-tomato-advertising`, problem `tie-breaker` ·
1 objektiv · 4674 dimensione · publikuar 24 mars 2026.

## Historia
Luna Tomato Industries dëshiron të transmetojë një mesazh reklamues në kod Morse duke
shfrytëzuar **okultimet natyrore**: sa herë një anije kalon para Hënës (nga këndvështrimi i Tokës)
ajo errëson pak dritë, e cila interpretohet si pikë ose vizë Morse. Mesazhi është `" Tomatoes for sale "`:

```
- --- -- .- - --- . ... / ..-. --- .-. / ... .- .-.. .
```

## Detyra
Konfiguro dhe faso një flotë anijesh në orbita hënore të tilla që:

1. dritaret e kombinuara të okultimit të rindërtojnë formën e valës Morse;
2. **numri i anijeve të jetë sa më i vogël**;
3. gabimi mesatar katror (**MSE**) mes sinjalit të rindërtuar dhe objektivit të jetë **≤ 0.05**.

Tri familje orbitash periodike (në sistemin Tokë–Hënë, CR3BP): **Distant Retrograde (DRO)**,
**Lyapunov** dhe **Axial**. Maksimumi **5 anije për orbitë**. Të gjitha okultimet kanë të njëjtën
amplitudë (=1) dhe kohëzgjatje fikse.

## Të dhënat
| Madhësia | Vlera |
|---|---|
| Orbita DRO / Lyapunov / Axial | 188 / 291 / 300 (gjithsej N = 779) |
| Periudha sinodike Tokë–Hënë | 27.8511 ditë |
| Gjerësia e një dritareje okultimi (`udp.width`) | 0.1036 ditë |
| Kampione të sinjalit (`udp.t`) | 2710 (hap `dt = width/10`) |
| Kohëzgjatjet Morse (në njësi të `width`) | pikë 2, vizë 5, hapësirë 2, hapësirë shkronje 5, hapësirë fjale 7 |
| Pragu i MSE | 0.05 (≈ 135 kampione të gabuara nga 2710) |

Skedarët `data/spoc4/cmc/db_dro.txt`, `db_lyap.txt`, `db_axial.txt` përmbajnë për çdo orbitë:
`x, y, z, vx, vy, vz, period, freq(s), amp(s)`. Kodi përdor vetëm frekuencat
(kolona 7 për DRO; kolonat 7 dhe 8 për Lyapunov/Axial). Amplitudat injorohen (të gjitha = 1).

> Shënim: faqja zyrtare liston kolonat si `occultation_frequency, occultation_amplitude` në renditje
> të ngatërruar; kodi (`official_udp.py`) është autoritativ: kolona 7 është frekuenca.

## Vektori i vendimit `x` (gjatësi N + 5N = 4674)
```
x[:N]   -> sel[i] ∈ {0..5}: numri i anijeve në orbitën i      (rendi: DRO, Lyapunov, Axial)
x[N:]   -> faza ∈ [0, 2π) për çdo anije; blloku i orbitës i është x[N + 5i : N + 5i + 5]
```
Vetëm `sel[i]` fazat e para të bllokut përdoren; të tjerat injorohen.

## Si ndërtohet sinjali (nga `official_udp.py`)
Çdo anije jep një tren kutish periodike me gjerësi `width`:

* DRO: 1 tren, qendra `(2π − φ)/(2π) / f₁`, periudha `1/f₁`.
* Lyapunov/Axial: 2 trena — qendra `(2π − φ)/(2π) / f₁` (periudha `1/f₁`) dhe `(φ + π) / f₂` (periudha `1/f₂`).

Sinjali i rindërtuar është shuma e të gjitha kutive, e prerë në `[0, 1]`; `MSE = mean((rec − target)²)`.

## Objektivi
```
nëse MSE > 0.05 :  obj = 5·N + 1000·(√MSE − √0.05)        # e pavlefshme, penalizohet
përndryshe       :  obj = numri i anijeve                   # minimizo
```
## Leaderboard (gusht–nëntor 2026)
Top score **28** anije. Pas tij: 29, 29, 29, 32, 34, 35, 36, 37, 42.
Garës i kaloi afati zyrtar më 30 qershor 2026; portali pranon ende dorëzime, por ato nuk numërohen.
