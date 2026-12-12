# Relabel check: planar faults with symmetry-breaking restarts

GRACE, label protocol; restarts: unrelaxed + rattle (σ 0.02 Å, 2 seeds), relaxed label + rattle. Changed = best minimum lower by ≥ 1.0 meV/atom and structure differs by > 0.05 Å. Saddle = the rattled label itself drops.

## team planar data: 1978 cells, 198 compounds

- Protocol check: LAMMPS label vs our ASE run from the same cell: |ΔE| < 1 meV/atom for 98% (median -0.00 meV/atom; LAMMPS lower by ≥ 1 for 1%, higher for 1%).
- **Changed labels: 120 (6.1%)** in 20 compounds; saddle labels 111 (5.6%).
- Energy gain of the changed ones: median -2.5 meV/atom (p90 -21.3); structure moves by median 0.23 Å; new max |d| median 0.24 Å vs old 0.09 Å; 20 become > 1 Å (rearranging).

- Robustness of the new minimum (changed cells): restarts from the unrelaxed cell that reach it (within 1.0 meV/atom): 0 of 4: 4%, 1 of 4: 8%, 2 of 4: 7%, 3 of 4: 7%, 4 of 4: 74%.

| old label max \|d\| | n | changed | saddle |
|---|---|---|---|
| <0.05 | 961 | 1% | 1% |
| 0.05-0.1 | 806 | 7% | 7% |
| 0.1-0.2 | 149 | 25% | 22% |
| 0.2-0.5 | 28 | 4% | 4% |
| 0.5-1 | 5 | 0% | 0% |
| >1 (unstable) | 29 | 62% | 45% |

Compounds with changed labels: 20 of 198. Most affected: U-Fe 100% of 10, Tm-Pt 100% of 10, Pb-Au 100% of 10, Np-Ru 90% of 10, Nd-Ru 90% of 10, U-Ir 80% of 10, La-Ru 80% of 10, Pr-Ru 70% of 10, Np-Fe 70% of 10, Ge-Mg 70% of 10, Mg-In 60% of 10, Co-Ti 60% of 10, U-Os 50% of 10, Pr-Os 50% of 10, Zr-Ir 30% of 10

## generated planar data (gen_v1): 5930 cells, 593 compounds

- **Changed labels: 1297 (21.9%)** in 212 compounds; saddle labels 1011 (17.0%).
- Energy gain of the changed ones: median -21.0 meV/atom (p90 -163.5); structure moves by median 0.75 Å; new max |d| median 0.68 Å vs old 0.11 Å; 459 become > 1 Å (rearranging).

- Robustness of the new minimum (changed cells): restarts from the unrelaxed cell that reach it (within 1.0 meV/atom): 0 of 4: 1%, 1 of 4: 34%, 2 of 4: 14%, 3 of 4: 11%, 4 of 4: 40%.

| old label max \|d\| | n | changed | saddle |
|---|---|---|---|
| <0.05 | 1876 | 13% | 13% |
| 0.05-0.1 | 1861 | 20% | 20% |
| 0.1-0.2 | 916 | 24% | 24% |
| 0.2-0.5 | 662 | 29% | 24% |
| 0.5-1 | 338 | 27% | 4% |
| >1 (unstable) | 277 | 61% | 1% |

Compounds with changed labels: 212 of 593. Most affected: Yb-Ti 100% of 10, Yb-Cr 100% of 10, Y-Ti 100% of 10, U-Rh 100% of 10, U-Re 100% of 10, U-Mo 100% of 10, Tm-Pd 100% of 10, Tm-In 100% of 10, Ti-Ru 100% of 10, Th-Au 100% of 10, Tb-Ti 100% of 10, Sr-Co 100% of 10, Sr-Bi 100% of 10, Sn-Ni 100% of 10, Pu-V 100% of 10

