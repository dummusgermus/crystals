"""Planar-fault graphs of the generated compounds, stage 2 (training venv): cells.pkl + relaxed_part*.pkl ->
data/superset_planar_gen_v1.pt, in the format of build_superset.py planar (domain 'planar').

Same as build_planar_one: non-affine displacement (fractional change mapped with the initial cell, mean removed),
c-vector change cell_change_frac, is_defect = fault-layer atoms (template labels), dvec to the nearest fault atom,
pe0 / pe1 / force0 from GRACE, unstable = max |d| > 1 A or |dc_z| > 0.1. Extra field: conv (relaxation converged).

    python displacement/gen/build_planar_gen.py [--dir displacement/gen_data/planar_v1] [--out ...] [--workers 32]
"""
import argparse
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
sys.path.insert(0, DISP)
from build_superset import SYMBOL_TO_Z, assemble, nearest_defect_vec  # noqa: E402


def build(args):
    c, r = args
    pos, H0, T = c["pos"], c["cell"], np.asarray(c["types"])
    H1, p1 = r["cell1"], r["pos1"]
    s = p1 @ np.linalg.inv(H1) - pos @ np.linalg.inv(H0); s -= np.round(s)
    d = s @ H0; d -= d.mean(0)
    dc = (H1[2] - H0[2]) @ np.linalg.inv(H0)
    is_def = np.asarray(c["is_fault"], float)
    dvec = nearest_defect_vec(pos, H0, np.flatnonzero(is_def > 0.5))
    A, B = c["elements"]
    meta = dict(domain="planar", folder=c["folder"], element_a=A, element_b=B, stack_sequence=c["folder"].split("_", 1)[1],
                dE_total=float(r["pe1"].sum() - r["pe0"].sum()), n_full=len(pos),
                cell_change_frac=torch.tensor(dc, dtype=torch.float).unsqueeze(0),
                max_disp=float(np.linalg.norm(d, axis=1).max()), particle_ids=torch.tensor(c["ids"]),
                conv=bool(r["conv"]))
    meta["unstable"] = bool(meta["max_disp"] > 1.0 or abs(dc[2]) > 0.1)
    g = assemble(np.arange(len(pos)), pos, H0, T, r["pe0"], r["pe1"], r["force0"], d, dvec, is_def,
                 {1: SYMBOL_TO_Z[A], 2: SYMBOL_TO_Z[B]}, meta)
    g.rel = torch.tensor(pos, dtype=torch.float)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(DISP, "gen_data", "planar_v1"))
    ap.add_argument("--out", default=os.path.join(DISP, "data", "superset_planar_gen_v1.pt"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    cells = {c["id"]: c for c in pickle.load(open(os.path.join(a.dir, "cells.pkl"), "rb"))}
    rel = [r for f in sorted(glob.glob(os.path.join(a.dir, "relaxed_part*.pkl"))) for r in pickle.load(open(f, "rb"))]
    print(f"{len(cells)} cells, {len(rel)} relaxed", flush=True)
    if a.workers <= 1:  # serial (~0.1-0.4 s per cell); the 94-worker pool hung on returning torch tensors
        graphs = []
        for i, r in enumerate(rel):
            graphs.append(build((cells[r["id"]], r)))
            if i % 500 == 0:
                print(f"{i}/{len(rel)}", flush=True)
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            graphs = list(ex.map(build, [(cells[r["id"]], r) for r in rel], chunksize=16))
    graphs.sort(key=lambda g: g.folder)
    torch.save(graphs, a.out)
    print(f"-> {a.out}: {len(graphs)} graphs, unstable {sum(g.unstable for g in graphs)}, "
          f"not converged {sum(not g.conv for g in graphs)}, compounds {len({(g.element_a, g.element_b) for g in graphs})}")


if __name__ == "__main__":
    main()
