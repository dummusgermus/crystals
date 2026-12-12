"""Planar-fault cells for the generated compounds (gen_v1), stage 0 (training venv).

The team's planar cells (Laves_Planar_Defects, LavesZCaCu5Stacker with lat_a = C15 lattice constant) are, per
stacking sequence, ONE template scaled by the lattice constant (checked: every compound's unrelaxed cell = the
Ag-Be cell x a/a_AgBe to dump precision 1e-4 A, identical ids / types / fault labels). So new compounds get the
10 team sequences by scaling the Ag-Be templates with a_new / a_AgBe (a_new: gen_v1 gen.json, GRACE C15 bulk,
same protocol as the team's bulk step, RESULTS.md pilot). The scale rule is checked on team compounds against
the team's own planar cells (lattice constants from the team point data).

    python displacement/gen/planar_cells.py displacement/gen_data/planar_v1/cells.pkl
Output: list of dicts in mixed/grace_relax.py's 'cells' format: id (= folder <A-B>_<seq>), compound, folder,
elements, types, pos, cell (rows), is_fault, ids. Stage 1: grace_relax.py cells (team protocol: c vector free,
fmax 1e-3, no rattle), stage 2: gen/build_planar_gen.py.
"""
import json
import os
import pickle
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); CODE = os.path.dirname(DISP)
sys.path.insert(0, DISP)
from build_superset import old_planar_labels  # noqa: E402
from dumpio import read_dump  # noqa: E402

RU = os.path.join(CODE, "Laves_Planar_Defects", "SIMULATIONS")
REF = "Ag-Be"


def team_a():
    """C15 cubic lattice constant per team compound, from the 3000-atom point cells (5 x 5 x 5)."""
    return {f"{g.element_a}-{g.element_b}": float(g.cell0[0, 0, 0]) / 5
            for g in torch.load(os.path.join(DISP, "data", "superset_point.pt"), weights_only=False)}


def main():
    out_path = sys.argv[1]
    seqs = sorted({f.split("_", 1)[1] for f in os.listdir(RU)})
    lab = old_planar_labels(); A = team_a(); a_ref = A[REF]
    tmpl = {}
    for s in seqs:
        u = read_dump(os.path.join(RU, f"{REF}_{s}", "minimised.dump"))
        lf = lab[f"{REF}_{s}"]
        tmpl[s] = dict(pos=u["pos"] - u["origin"], cell=u["cell"], types=u["type"].astype(int), ids=u["ids"],
                       is_fault=np.array([lf.get(int(i), 0.0) > 0.5 for i in u["ids"]]))
    # check the scale rule on team compounds that have both point and planar data
    # (scale taken from the cell itself; for 8 of 196 team compounds the planar bulk lattice constant differs from
    # the point-data one by 1-16 %, i.e. the team's two bulk steps found different minima: Np-Mn, Pu-Mn, ...)
    dev, mism = [], []
    for c in sorted(A)[:60]:
        for s in seqs[:3]:
            f = os.path.join(RU, f"{c}_{s}", "minimised.dump")
            if c == REF or not os.path.isfile(f):
                continue
            u = read_dump(f); k = np.linalg.norm(u["cell"][0]) / np.linalg.norm(tmpl[s]["cell"][0])
            dev.append(max(np.abs(u["pos"] - u["origin"] - tmpl[s]["pos"] * k).max(), np.abs(u["cell"] - tmpl[s]["cell"] * k).max()))
            mism.append(abs(k / (A[c] / a_ref) - 1) > 1e-4)
    print(f"template check on {len(dev)} team cells: max deviation {max(dev):.2e} A (median {np.median(dev):.1e}); "
          f"planar lattice != point lattice in {sum(mism)} cells")
    assert max(dev) < 2e-3, "team planar cells are not the scaled Ag-Be template"
    root = os.path.join(DISP, "gen_data", "gen_v1", "SIMULATIONS")
    cells = []
    for d in sorted(os.listdir(root)):
        j = os.path.join(root, d, "gen.json")
        if not os.path.isfile(j):
            continue
        g = json.load(open(j)); comp = g["compound"]; k = g["a"] / a_ref
        for s in seqs:
            t = tmpl[s]
            cells.append(dict(id=f"{comp}_{s}", compound=comp, folder=f"{comp}_{s}", elements=comp.split("-"),
                              types=t["types"], pos=t["pos"] * k, cell=t["cell"] * k, is_fault=t["is_fault"], ids=t["ids"]))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pickle.dump(cells, open(out_path, "wb"), protocol=4)
    print(f"{len(cells)} cells ({len(cells) // len(seqs)} compounds x {len(seqs)} sequences) -> {out_path}")


if __name__ == "__main__":
    main()
