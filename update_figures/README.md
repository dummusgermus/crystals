# Figures for UPDATES.md

One or more figures per step. `make_figures.py` regenerates all of them (sources listed in its header).
New figures exist as PNG and PDF; *detail* figures are copies of the existing study plots.

| file | what it shows |
|---|---|
| `A1_element_encoding.png` | Per-setting R_tot change of pair_props_edge vs the old type-1/2 label; mean gain of the top encodings. |
| `A1_detail_encodings_vs_current.png` | Encoding sweep: best encodings vs current (existing figure, copied) |
| `A2_plateau_fix.png` | Plateau study (11 recipes) and confirmation: the combined fix halves the planar error. |
| `A2_detail_plateau_results.png` | Plateau study overview (existing figure, copied) |
| `A3_deeper_cgcnn.png` | CGCNN 4 layers + 16 RBF vs 2 layers, paired over 9 seeds. |
| `A3_detail_arch_results.png` | Architecture sweep overview (existing figure, copied) |
| `A4_loss_weight.png` | Transformer with the raised total-energy weight λ vs the old λ. |
| `A5_production_retrain.png` | Old vs retrained production models on the delivery validation set (dots: single seeds). |
| `A5_detail_retrain_results.png` | Production retrain overview (existing figure, copied) |
| `A6_ensemble.png` | Gain of averaging K seeds over the average single model, all 24 test splits. |
| `A6_detail_ensemble_results.png` | Ensemble study overview (existing figure, copied) |
| `B1_graph_inputs.png` | Effect of the initial-force inputs and the cumulative phase 1–5 progression (from RESULTS.md). |
| `B1_detail_progression.png` | Displacement prediction: what each step buys (existing figure, copied) |
| `B2_painn.png` | CGCNN with equivariant head vs PaiNN (from RESULTS.md phases 3–5). |
| `B2_detail_final_models.png` | PaiNN final models: parity, magnitude, error vs distance (existing figure, copied) |
| `B3_recipe.png` | PaiNN old vs DefiNet recipe; DefiNet with our inputs (runs_ext, runs_ext2). |
| `B4_vs_published.png` | Ours vs DefiNet / E3Relax on our data and on their benchmarks (bench_data/bench_summary.json). |
| `B4_detail_vs_definet_e3relax.png` | Report fig 2 (existing figure, copied) |
| `B5_joint_model.png` | Separate vs joint model and the joint ensemble that became production (runs_joint). |
| `B5_detail_joint_vs_separate.png` | Joint vs separate (existing figure, copied) |
| `B6_multitask_energy.png` | Multi-task (positions + energy) vs single-task (runs_energy). |
| `B6_detail_energy_multitask.png` | Energy multi-task study (existing figure, copied) |
| `B7_unified_mixed.png` | Unified PaiNN zero-shot vs mixed-trained (runs_unified). |
| `B7_detail_unified_mixed.png` | Unified model on mixed cells (existing figure, copied) |
| `B8_harmonic_energy.png` | Energy head with and without the harmonic term; PaiNN vs CGCNN / Transformer (energy_compare). |
| `B8_detail_energy_vs_gnn.png` | Report fig 7 (existing figure, copied) |
| `B8_detail_unified_vs_separate.png` | Report fig 1: unified vs separate models (existing figure, copied) |
| `B9_data_generator.png` | Our generator vs the team's LAMMPS labels: agreement and the saddle-point labels (existing figure, copied) |
| `B10_generated_data.png` | Adding generated antisites, vacancies and planar faults (runs_gen, runs_full). |
| `B10_detail_gen_data.png` | Report fig 8: generated antisites (existing figure, copied) |
| `B10_detail_data_types.png` | Report fig 10: vacancies and generated planar faults (existing figure, copied) |
| `B11_production.png` | Production ensemble versions on the shared team validation set; coverage from the paired split runs. |
| `B11_detail_positions.png` | Report fig 3: production positions, held out (existing figure, copied) |
| `B11_detail_energy.png` | Report fig 5: production energy, held out (existing figure, copied) |
| `B11_detail_examples.png` | Report fig 4: example displacement fields (existing figure, copied) |
| `B12_trust.png` | Failure flag and hybrid warm start (failure/FINDINGS.md, failure/warm/REPORT.md). |
| `B12_detail_detectability.png` | Failure detectability (existing figure, copied) |
| `B12_detail_warm_start.png` | Warm start (existing figure, copied) |
| `C1_relabelling.png` | Original strain-scan labels vs our fixed-strain GRACE relabelling. |
| `C1_detail_data.png` | Strain data overview (existing figure, copied) |
| `C2_far_field.png` | Host instability vs strain, far-field share of local cells, and the instability flag. |
| `C3_strain_training.png` | Zero-shot vs clean-strain-trained model on unseen strain compounds and the original test sets. |
| `C3_detail_models.png` | Strain models incl. the all-cells variant and parity (existing figure, copied) |
| `C4_production_data.png` | Training-data composition of the current and the new production ensemble. |
