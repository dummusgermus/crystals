# Failure analysis of the displacement / energy model

Model: `joint_painn_rt8.9_buf4_k3_hk3_base+cyc+force_st1_eqvF_l1_norm_std_ema_nodf_ew0.3_uni_mx_eh_dfrecipe_genv1_vac_pl` (current production recipe: team + generated antisites, vacancies and planar faults), 2-seed ensemble per union split. Every structure is predicted by a model that never saw its compound: team compounds from the 3 union test splits, new compounds = the 119 held-out generated compounds. 3305 moving structures (1639 team, 1666 new), 382 of them builder-unstable. Fail = r_disp > 0.3 or unstable.

Pristine control cells (201): predicted max |d| median 4.4e-05 A, max 0.016 A — no false motion.

Stable failures: median absolute error norm 0.35 A vs 0.021 A for ok structures; direction cosine 0.87 vs 1.00; |pred|/|true| 0.74.

## 1. Overview: how often and why the model fails (F1)

All held-out structures, including cells the builder flags as unstable. Fail = r_disp > 0.3.

| set | type | n | ok | unstable cell | off-centre antisite | large relaxation | unstable compound | f-element A site | tiny relaxation | other |
|---|---|---|---|---|---|---|---|---|---|---|
| team | antisites | 164 | 66% | 17% | 7% | 3% | 1% | 1% | 1% | 4% |
| team | vacancies | 164 | 65% | 18% | 0% | 4% | 1% | 4% | 2% | 5% |
| team | planar | 739 | 80% | 4% | 0% | 3% | 4% | 5% | 3% | 1% |
| team | mixed | 572 | 64% | 4% | 0% | 23% | 3% | 3% | 0% | 3% |
| new | antisites | 238 | 39% | 49% | 5% | 2% | 0% | 0% | 0% | 3% |
| new | vacancies | 238 | 37% | 48% | 0% | 6% | 0% | 0% | 2% | 6% |
| new | planar | 1190 | 66% | 3% | 0% | 14% | 8% | 2% | 3% | 3% |

## 2. Relaxation size (F2)

| true max \|d\| (A) | <0.02 | 0.02-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 | >1 |
|---|---|---|---|---|---|---|---|
| point: fail rate (n) | 14% (7) | 20% (60) | 23% (88) | 22% (185) | 53% (215) | 71% (106) | 100% (143) |
| planar: fail rate (n) | 34% (85) | 14% (628) | 13% (686) | 40% (243) | 80% (174) | 96% (52) | 100% (61) |
| mixed: fail rate (n) | 10% (10) | 6% (68) | 14% (84) | 20% (188) | 55% (141) | 88% (59) | 100% (22) |

Stable cells with max |d| >= 0.2 A: 610, median |pred|/|true| 0.82; below 0.2 A: 1.01.
Unstable cells: 382, median true max |d| 1.25 A, predicted 0.18 A, median |pred|/|true| 0.13.

## 3. Compounds close to instability (F3)

- stable cells, no unstable cell in compound: n 2019, median r_disp 0.130, failing 19%
- stable cells, compound has unstable cells: n 904, median r_disp 0.248, failing 45%

- team point: compound identity explains 83% of the variance of log r_disp (stable cells)
- team planar: compound identity explains 76% of the variance of log r_disp (stable cells)
- team mixed: compound identity explains 65% of the variance of log r_disp (stable cells)
- new point: compound identity explains 68% of the variance of log r_disp (stable cells)
- new planar: compound identity explains 71% of the variance of log r_disp (stable cells)

## 4. Chemistry map (F4)

- 202 held-out compounds. Correlation between a compound's failure fraction and its unstable fraction: 0.67.
- Worst elements (failure fraction of all their cells, >= 20 cells): Sr (A) 100% of 42, Cs (A) 100% of 22, U (A) 98% of 50, Cu (A) 81% of 36, Bi (A) 75% of 56, Cr (B) 71% of 78, Os (B) 66% of 136, Np (A) 65% of 144, Mg (A) 61% of 70, Ce (A) 61% of 166
- Best: Ni (B) 14% of 132, Ca (A) 14% of 42, Sc (A) 14% of 44, Cu (B) 13% of 70, Ho (A) 12% of 94, Rh (B) 7% of 146, Er (A) 5% of 130, W (B) 4% of 114
- Simple descriptors barely predict the error of stable cells (Spearman with r_disp): radius ratio A/B -0.05, electronegativity difference -0.16, # compounds with A -0.01, # compounds with B -0.03

## 5. Planar faults (F5)

| sequence | team: fail % | team: median r (stable) | new: fail % | new: median r (stable) | new: unstable % |
|---|---|---|---|---|---|
| XY' | 15% | 0.072 | 17% | 0.095 | 0% |
| XY'X | 15% | 0.086 | 24% | 0.143 | 2% |
| XY'XY | 14% | 0.094 | 28% | 0.152 | 3% |
| XYZ'Y' | 15% | 0.085 | 26% | 0.134 | 3% |
| XY'XYZXY | 23% | 0.136 | 39% | 0.218 | 3% |
| XYZ'Y'X' | 15% | 0.095 | 33% | 0.180 | 3% |
| XYZ'Y'X'Z' | 16% | 0.110 | 34% | 0.204 | 3% |
| XY'XYZXYZXYZX | 28% | 0.193 | 49% | 0.256 | 6% |
| XYZ'Y'X'Z'Y'X'Z' | 22% | 0.144 | 44% | 0.242 | 3% |
| XYZ'Y'X'Z'Y'X'Z'Y'X'Z'Y'X' | 34% | 0.190 | 50% | 0.265 | 9% |

## 6. Energy (F6)

| −ΔE (eV) | <0.03 | 0.03-0.1 | 0.1-0.3 | 0.3-1 | 1-3 | >3 |
|---|---|---|---|---|---|---|
| point: median signed rel. error (stable) | +10% | +5% | +2% | +1% | +0% | – |
| planar: median signed rel. error (stable) | +7% | +2% | +0% | -3% | -38% | -28% |
| mixed: median signed rel. error (stable) | – | +4% | +9% | +6% | +2% | -43% |

Unstable cells: median −ΔE true 12.66 eV, predicted 0.52 eV (median rel. error 97%).

## 7. Can we see failures coming? Seed disagreement (F7)

u = ||d_seed0 − d_seed1|| over the scored atoms (A), from the two ensemble members; no label needed.

- all structures: AUC for flagging failures (incl. unstable) 0.86; unstable cells alone 0.85
- point: AUC for flagging failures (incl. unstable) 0.88; unstable cells alone 0.86
- planar: AUC for flagging failures (incl. unstable) 0.88; unstable cells alone 0.85
- mixed: AUC for flagging failures (incl. unstable) 0.89; unstable cells alone 0.81

| flag the most uncertain | failures caught | failure rate of the rest | median r_disp of the rest |
|---|---|---|---|
| team: top 10% | 31% | 21.7% (all: 28.3%) | 0.130 |
| team: top 20% | 52% | 17.1% (all: 28.3%) | 0.111 |
| team: top 30% | 67% | 13.3% (all: 28.3%) | 0.099 |
| new: top 10% | 23% | 36.0% (all: 42.1%) | 0.194 |
| new: top 20% | 45% | 29.0% (all: 42.1%) | 0.169 |
| new: top 30% | 62% | 23.0% (all: 42.1%) | 0.149 |

