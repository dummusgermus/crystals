# What we changed and what it bought us (element-aware encoding → strain scan)

*Status: 12.12.2026. Only the changes we kept are listed, in the order we made them. Things we tested and dropped are left out. Details are in the linked files.*

**Figures:** `update_figures/` has one or more figures per step, named by step (`A1_…`, `B7_…`, `C3_…`); see `update_figures/README.md`. Regenerate them with `.venv/bin/python update_figures/make_figures.py`.

How to read the numbers:
- **R_tot**: median relative error of a structure's total defect energy.
- **MAE**: per-atom energy error (meV/atom).
- **r_disp**: per structure |displacement error| / |true displacement|, median over structures. 0 = perfect; 1 = no better than predicting no motion.
- **ΔE rel.**: median relative error of the relaxation energy.
- "Unseen compounds" = test compounds never seen in training (compound split). This is the honest measure of transfer to new chemistry.

---

## Part A: the energy GNNs (CGCNN / Graph Transformer), 12.–16.11.

Details: `MODEL_OPTIMISATION_SUMMARY.md`, `CHANGES_SUMMARY.md`.

### A1. Element-aware atom encoding (`pair_props_edge`)
- **Before:** each atom was only "type 1 or 2" (A or B site). Ag-Be and Ba-Al looked identical to the model.
- **Now:** each atom carries:
  - 11 physical properties of its own element;
  - the same 11 properties of the partner element;
  - its A/B role;
  - two bond features: bond length relative to the atomic radii, and the electronegativity difference.
- **Gain:** R_tot −11 pp and MAE −14 %, better in 8 of 8 settings (p ≈ 1e-5). It also transfers better to unseen element pairs.
- The encoding is stored in each checkpoint, so the export picks it up automatically.

### A2. Training recipe that fixes the plateau
- **Problem:** runs got stuck predicting about the median for hundreds of epochs, mainly planar CGCNN.
- **Fix, all parts together:**
  - learning rate 1e-3;
  - gradient clipping 1.0;
  - cosine schedule with 20 warm-up epochs;
  - median/MAD target scaling (robust to the heavy tail of corrections).
- **Gain:** planar CGCNN R_tot 49.8 → 26.9 % and MAE −51 %, better in 12 of 12 paired runs; point CGCNN R_tot −4.4 pp.

### A3. Deeper CGCNN with radial-basis distances
- 4 layers instead of 2; bond length expanded into 16 radial basis functions.
- **Gain:** R_tot −4.2 pp (4/4 settings) and MAE −11.5 %.

### A4. Higher total-energy loss weight (Transformer)
- λ raised: point 0.02 → 0.06, planar 0.01 → 0.3.
- **Gain:** planar Transformer R_tot 36.5 → 9.8 % (random split) and 51.9 → 28.9 % (held-out chemistry), 9 of 9 seeds.

### A5. Production retrain, deployed 16.11.
All four production models retrained with A1–A4 (backup: `production_backup_2026-11-16/`):

| model | MAE old → new (meV/atom) | R_tot old → new |
|---|---|---|
| CGCNN point | 12.0 → 5.6 | 34.8 → 11.4 % |
| CGCNN planar | 26.5 → 6.1 | 32.8 → 7.0 % |
| Transformer point | 7.3 → 6.9 | 16.0 → 9.9 % |
| Transformer planar | 32.9 → 12.8 | 46.5 → 7.4 % |

### A6. Seed ensemble as an "accurate mode"
- Mean of 5 seeds, enabled with `--job-profile global_v2_ensemble`.
- Beats a single model in 24 of 24 test splits: R_tot −3.6 pp, MAE −6 %.
- Cost: inference goes from 2.4–3.9 ms to 5.8–10.8 ms per crystal.

---

## Part B: predicting the relaxation itself (positions + energy)

Details: `displacement/RESULTS.md` (full log), `displacement/SUMMARY.md` (current state).

The new task is to predict, per atom, the displacement from the unrelaxed to the relaxed structure (GRACE). The relaxation energy and, for fault cells, the cell change are predicted as well.

### B1. What the graph needs (phases 1–5, ~600 runs)
- **Initial GRACE forces as inputs.** This was the biggest single win. We use |F|, the force projections on the bonds, and the force as the start vector of the equivariant output. Planar r_disp went from 0.29 to 0.18; point from 0.16 to 0.14. The forces come free with the unrelaxed single point.
- **Edges:** the first 3 neighbour shells (k3).
- **Equivariant output is necessary.** A non-equivariant head had negative skill.
- **LayerNorm, equivariant vector norm and standardised inputs** (`--norm --std-inputs`). Without them, unseen compounds got predictions of 10–10¹³ Å. After the fix, null defects stay ≤ 0.03 Å.
- **Train on stable structures only.** About 10 % of the cells rearrange globally.

### B2. Switch to PaiNN
- The equivariant PaiNN backbone (vector features) beats CGCNN with an equivariant head, especially on planar faults.
- After B1, point r_disp was 0.100 and planar 0.142 (unseen compounds, 2-seed ensemble). A baseline that scales the initial force by one fitted constant scores 0.62 / 0.72.

### B3. DefiNet training recipe for PaiNN
- L1 loss, hidden size 512, lr 1e-4, EMA, AMSGrad, batch size 4, 250 epochs.
- **Gain:** point r_disp val/test 0.104 / 0.185 → 0.080 / 0.158.
- Our inputs (GRACE forces + k3 graph) also make DefiNet itself much better: point test r_disp 0.295 → 0.150.

### B4. Better than the published models
- **On our data** (test r_disp, point / planar):
  - DefiNet as published 0.30 / 0.28;
  - E3Relax 0.27 / 0.29;
  - ours 0.14 / 0.14 (single model), 0.13 / 0.12 (ensemble).
- **On the authors' own benchmarks, with their splits:** PaiNN + GRACE + recipe is best or tied on MP, JARVIS and vdW.

### B5. One joint model for point defects and planar faults
- It matches the separate models and improves planar faults.
- **Ensemble of 2 PaiNN + 2 DefiNet:** point 0.129, planar 0.125 (unseen compounds).
- This became the first production position model (`displacement/production/`, `predict_disp.py`).

### B6. Energy as a second output (multi-task)
- A per-atom energy head on the same PaiNN, energy weight λ = 0.3.
- Learning energy also helps positions: point −0.009 (6/6 runs), planar −0.006 (5/6).

### B7. Unified model incl. mixed cells (antisite inside a planar fault)
- **Mixed data** generated by us: 1536 GRACE-relaxed cells, 193 compounds.
- **No domain switch:** separate per-atom channels for "point defect" and "fault", one displacement scale, and a cell head for all periodic cells.
- **Mixed cells in training are essential:** mixed r_disp 0.39 zero-shot → 0.22 trained. Unification costs nothing on the pure domains.

### B8. Harmonic-residual energy
- Energy = −½ Σ F₀·d_pred (the harmonic estimate) + a learned correction.
- **Gain:** energy error −1.2 / −1.8 / −2.0 pp (point / planar / mixed; 5–6 of 6 runs better).
- Final multi-task numbers (unseen compounds): ΔE 6.0 / 9.7 / 7.1 %.
- One multi-task model beats separate energy and position models; a separate energy model is worse.
- **Against the deployed energy GNNs** (same structures, unseen compounds): ΔE 6.9 / 9.7 % (point / planar) vs CGCNN 17.7 / 26.4 % and Graph Transformer 20.7 / 29.7 %, i.e. 2.5–3× better.

### B9. Our own data generator (validated)
- ASE + the same GRACE potential, following the team's recipe.
- On the team's own compounds it reproduces their labels to 0.04 meV (median energy) and 0.2 % (displacements).
- Adds a 0.02 Å random nudge and keeps the lower-energy of 2 seeds. This avoids saddle-point labels: about 4 % of the team's 8a antisite labels turned out to be saddles.

### B10. Generated training data: new chemistry
- **New point-defect compounds (gen_v1):** 593 new element pairs, 1654 antisite cells after QC.
  - Unseen generated compounds: r_disp 0.45 → 0.17, ΔE 29 → 10 % (6/6 runs).
  - The team test compounds are unchanged or better.
- **Vacancies** (team + generated):
  - Without vacancy training the model cannot do them (r_disp ≈ 0.5, ΔE 50–72 %).
  - With them: 0.14 / 8 % (team compounds), 0.17 / 11 % (new compounds).
  - They also slightly improve antisites (−0.011 r_disp, 6/6).
- **Generated planar faults** (5930 cells):
  - Planar faults of new compounds: 0.43 / 32 % → 0.19 / 11 % (6/6).
  - Team planar r_disp 0.132 → 0.117 (6/6).

### B11. Production retrains
- **28.11.:** team + generated antisites (backup `production_pre_gen/`).
- **30.11.:** + vacancies + generated planar faults (backup `production_full_pre/`).
- **Current production**, held-out 10 % of compounds:

| | r_disp | ΔE rel. |
|---|---|---|
| point | 0.065 | 4.2 % |
| planar | 0.110 | 5.6 % |
| mixed | 0.157 | 4.9 % |

- **Cost:** about 2.4 s per cell end to end, mostly graph construction on CPU. The model forward pass takes about 15 ms.

### B12. Knowing when not to trust it
- Disagreement between two seeds flags failures: AUC 0.86.
- Flagging the 30 % most uncertain cells catches 62–67 % of failures.
- **Hybrid:** GRACE started from the model's prediction ends in the same minimum in 95 % of the cells the model gets right, with about 35 % fewer steps.

---

## Part C: antisite strain scan (December)

Details: `displacement/strain/REPORT.md`, `displacement/strain/COMPARE.md`, plot `displacement/plots/strain/S2_models.png`.

### C1. Making the colleague's data usable
- **The data:** 200 C15 systems, 648-atom cells, defects X ∈ {H, Cr, Fe, Co, Ni}, 21 strains from −10 to +10 %: 39,480 cells.
- **Problem 1:** only the 0 % cells were actually relaxed. The strained cells were the 0 % result scaled.
- **Problem 2:** his 0 % relaxation also relaxed the box, so his defect energies contain pressure–volume work (up to −89 eV).
- **What we did:**
  - relabelled all 39,480 cells with GRACE at fixed strain, in the pristine strained cell;
  - added encodings for ternary cells and H;
  - used a loss over full cells.

### C2. Far field: verified
- In normal cells the far field is small: 2.7 % of the displacement lies beyond 8.9 Å.
- The large far-field effect is that the strained host lattice itself is unstable. That holds for 16 % of the systems at 0 % strain and 74 % at +10 %.
- Cells on such hosts rearrange as a whole, with "defect energies" down to −230 eV. That is a host phase change, not a defect property.
- A pristine host stability test (rattle + relax) flags these cells: recall 85 %, precision 92 %.

### C3. Strain data in training (clean cells only)
- Unseen test compounds, all 21 strains, 11,394 stable cells:

| | current model | + clean strain data |
|---|---|---|
| r_disp | 0.58 | **0.185** |
| defect energy MAE | 0.25 eV | **0.056 eV** |
| energy-vs-strain slope R² | 0.46 | **0.97** |

- Strains never used in training are predicted as well as the training strains.
- No regression on the original test sets.
- Training on all cells instead (including rearranging ones) damages the energy head. The clean filter matters.

### C4. Production with strain data (in progress)
- The full production ensemble (2 PaiNN + 2 DefiNet) is being retrained with the clean strain data. Installation is approved.
- The current production will be backed up to `production_pre_strain/` before the new models go in.
