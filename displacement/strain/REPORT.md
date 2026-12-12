# Antisite strain scan: what the data is, what was wrong with it, and how it is now in the model

## 1. The dataset (antisite_strain_scan/)
- 200 C15 Laves systems, 648-atom 3×3×3 supercells, defects X ∈ {H, Cr, Fe, Co, Ni} on A/B sites: 1,880 defect cases.
- 21 homogeneous strains −10 … +10 % → 39,480 defect cells. That is the "30k+" number, but **only the 0 % cells were relaxed**.
  The strained cells are the 0 % minimum scaled affinely, not relaxed.
- The colleague's 0 % relaxation also relaxed the box (volume up to ~3 %, plus shear). The strained cells are that box scaled,
  so his E_def(s) contains P·ΔV work against the strained host: up to −89 eV at −10 %, −46 eV even at 0 % (Tb-Mn).

## 2. Why it was not directly compatible
| issue | fix |
|---|---|
| no relaxed labels at ±strain | GRACE (SMAX) positions-only relaxation of all 39,480 cells (relax_strain.py, 97.8 % converged) |
| defect box ≠ pristine strained box | second relaxation in the *pristine* strained cell = fixed-strain labels (relax_fixed.py, final labels) |
| ternary cells, H, 648-atom full cells | atom encodings (ternary partner, H/S), loss over all atoms (views.py `loss_all`), build_graphs.py |
| strained host lattice itself unstable | rattle + relax of every pristine host at every strain (pristine_stability.py → host_unstable.json) |

## 3. "Not only the defect site but also the far field": verified, with nuance
- Stable local cells: median 2.7 % of Σ|d|² lies beyond 8.9 Å (p90 19 %). There is a far field, but it is small.
- The large far-field effects are **host-lattice instabilities**. Pristine hosts are unstable (rattle drops > 1 meV/atom) in 16 % of
  systems at 0 %, 33 % at −10 % and 74 % at +10 %. 84–87 % of rearranging/collective defect cells sit on such hosts.
- 11,293 cells rearrange (max |d| > 1 Å; ~12 % under compression → ~80 % at +10 %), and ~2,100 are collective (> 50 % of |d|² beyond 8.9 Å).
  Their "defect energy" is a host phase-change energy (median −60 eV, down to −230 eV), not a defect property.
- Clean cells (stable host, local relaxation): 25,136.

## 4. Training (production recipe, 3 union splits, test compounds never seen)
Extra training data: strain cells at 7 strains (−10,−6,−3,0,3,6,10 %) of the training compounds. Test: test compounds at all 21 strains.

| stable test cells (11,394) | current model (zero-shot) | + strain (all cells) | **+ strain (clean cells)** |
|---|---|---|---|
| median r_disp | 0.582 | 0.184 | **0.185** |
| failure share (r > 0.3) | 90 % | 27 % | **24 %** |
| far-field r (> 8.9 Å) | 0.99 | 0.43 | **0.42** |
| E_def MAE (eV) | 0.253 | 0.151 | **0.056** |
| E_def MAE, interpolation strains | 0.249 | 0.157 | **0.056** |
| slope dE_def/dε R² | 0.46 | −0.56 | **0.97** |

Baselines for E_def MAE: unrelaxed 0.45 eV, colleague's cells 0.42 eV, true 0 % relaxation energy at every strain 0.15 eV.

Original test sets (mean of 3 splits), current → clean-trained: point r 0.134 → 0.138, planar r 0.118 → 0.121, mixed r 0.195 → 0.189,
point E_rel 0.070 → 0.070, planar E_rel 0.089 → 0.074. **No regression.**
Training on all cells instead damages the energy head (point E_rel 0.070 → 0.116, slope R² negative): the −60 eV rearrangement energies poison it.

Plot: plots/strain/S2_models.png. Full table: strain/COMPARE.md.

## 5. Flagging unstable cells (where the model should not be trusted)
flag_unstable.py → flag.json (test cells; target = rearranging or collective):
- Pristine host stability test (one GRACE relax per host and strain): recall 85 %, precision 92 %.
- Plus the clean model's predicted max |d| > 0.7 Å: recall 89 %, at the cost of 3 % of the stable cells.
- Predicted max |d| alone is weak (AUC 0.68–0.74). Of the cells on stable hosts, 6.5 % still rearrange and are hard to catch.

**Recommended workflow:** (1) pristine rattle test of the strained host → if unstable, stop (the host transforms);
(2) clean-trained model for positions and E_def; (3) treat predicted max |d| > 0.7 Å as "uncertain, relax explicitly".

## 6. Production candidate
runs_strain_final/: the production recipe (PaiNN, 2 seeds, --final, all compounds) + strain_train_clean.pt (all compounds, 7 strains).
**Not installed**: production checkpoints stay unchanged until approved.

## Files
relax_strain.py, relax_fixed.py, pristine_stability.py, build_graphs.py, make_sets.py, make_clean.py, eval_strain.py, compare.py,
flag_unstable.py; data/ (graph sets), eval/ (per-cell scores), m7/, m7c/, zs/ (predictions).
