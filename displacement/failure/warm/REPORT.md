# Hybrid test: GRACE warm start from the model prediction

1190 planar-fault cells of the 119 held-out new compounds (model never saw the compound). Cold = GRACE from the unrelaxed cell (the label run), warm = GRACE from unrelaxed + predicted displacement; same protocol (c vector + positions, FIRE then LBFGS, fmax 1e-3 eV/Å). Same minimum: |ΔE_final| < 1.0 meV/atom and max position difference < 0.05 Å.

| true max \|d\| | n | model fails | median steps cold | median steps warm | median saved | relax. energy recovered at start | same minimum | warm lower by ≥ 1 meV/at | warm higher by ≥ 1 meV/at |
|---|---|---|---|---|---|---|---|---|---|
| <0.05 | 371 | 23% | 58 | 38 | 35% | 96% | 98% | 2% | 0% |
| 0.05-0.1 | 394 | 14% | 66 | 44 | 34% | 97% | 91% | 8% | 0% |
| 0.1-0.2 | 180 | 39% | 66 | 51 | 22% | 90% | 82% | 17% | 0% |
| 0.2-0.5 | 152 | 78% | 130 | 120 | 16% | 46% | 56% | 12% | 2% |
| 0.5-1 | 52 | 96% | 282 | 206 | 20% | 10% | 15% | 21% | 13% |
| unstable (>1) | 41 | 100% | 544 | 451 | 13% | 1% | 2% | 44% | 37% |
| **all** | 1190 | 35% | 66 | 46 | 29% | 93% | 81% | 10% | 2% |

By model outcome:

| group | n | median steps cold | median steps warm | total steps warm / cold | same minimum |
|---|---|---|---|---|---|
| model good (r ≤ 0.3, stable) | 770 | 64 | 41 | 0.80 | 95% |
| model fails | 420 | 80 | 103 | 1.02 | 56% |

Total GRACE steps: cold 133066, warm 125391 (0.94×). Not converged: cold 0, warm 0.
