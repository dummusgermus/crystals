# Strain scan: zero-shot vs trained with strain data

Test = union-split test compounds (never trained on), all 21 strains; 3 splits pooled. Stable = local relaxation, host lattice stable at that strain. Interpolation strains = not in {-10,-6,-3,0,3,6,10}.

| metric | current model (zero-shot) | + strain data (all cells) | + strain data (clean cells) |
|---|---|---|---|
| stable test cells | 11394 | 11394 | 11394 |
| median r_disp (stable) | 0.582 | 0.184 | 0.185 |
|   near field (≤ 8.9 Å) | 0.555 | 0.171 | 0.173 |
|   far field (> 8.9 Å) | 0.992 | 0.431 | 0.423 |
| failure share (r > 0.3) | 0.904 | 0.268 | 0.240 |
|   r at training strains | 0.584 | 0.184 | 0.186 |
|   r at interpolation strains | 0.581 | 0.185 | 0.184 |
| E_def MAE stable (eV) | 0.253 | 0.151 | 0.056 |
|   training strains | 0.262 | 0.138 | 0.056 |
|   interpolation strains | 0.249 | 0.157 | 0.056 |
| E_def MAE unstable cells (eV) | 59.835 | 57.098 | 59.895 |
| E_def MAE all cells (eV) | 19.527 | 18.572 | 19.413 |
| dE_def/dε slope R² | 0.463 | -0.561 | 0.968 |
| slope MAE (eV/%) | 0.055 | 0.044 | 0.011 |

Baselines (stable, E_def MAE): unrelaxed 0.446 eV, colleague's cells 0.415 eV, true 0 % relaxation energy at every strain 0.154 eV. Slope R²: colleague 0.56, unrelaxed 0.62.

## Original test sets (team point/planar/mixed + generated), mean ± std over 3 splits

| metric | current model (zero-shot) | + strain data (all cells) | + strain data (clean cells) |
|---|---|---|---|
| point_r_disp | 0.134 ± 0.016 | 0.136 ± 0.020 | 0.138 ± 0.017 |
| planar_r_disp | 0.118 ± 0.005 | 0.116 ± 0.002 | 0.121 ± 0.006 |
| mixed_r_disp | 0.195 ± 0.015 | 0.194 ± 0.003 | 0.189 ± 0.010 |
| point_e_rel | 0.070 ± 0.003 | 0.116 ± 0.026 | 0.070 ± 0.010 |
| planar_e_rel | 0.089 ± 0.007 | 0.074 ± 0.012 | 0.074 ± 0.012 |

## Unstable cells (excluded above): true E_def and error of the clean-trained model

| category | cells | true E_def median (eV) | p5 | median abs. error (eV) | median r_disp |
|---|---|---|---|---|---|
| rearranging (max |d| > 1 Å) | 3977 | -59.87 | -231.8 | 60.722 | 1.00 |
| collective (far field > 50 %) | 1105 | -3.20 | -32.6 | 2.794 | 0.98 |
| local, but host lattice unstable | 366 | -2.33 | -6.7 | 0.095 | 0.39 |
| stable | 11394 | -0.15 | -5.2 | 0.021 | 0.18 |
