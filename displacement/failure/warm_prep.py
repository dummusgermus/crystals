"""Hybrid test, stage 1 (.venv): GRACE warm start from the model prediction, new-compound planar test cells.
Inputs per cell: unrelaxed cell (gen_data/planar_v1/cells.pkl), cold-start GRACE result (relaxed_part*.pkl: steps,
pe1, pos1, cell1), model prediction (failure/evallarge gen_planar_<run>.pt, split-0 model, compound unseen).
    python displacement/failure/warm_prep.py [run pattern] -> failure/warm/inputs.pkl
"""
import glob
import os
import pickle
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
PAT = sys.argv[1] if len(sys.argv) > 1 else "dfrecipe_genv1_vac_pl_s0_sp0"
D = os.path.join(DISP, "gen_data", "planar_v1")
cells = {c["folder"]: c for c in pickle.load(open(os.path.join(D, "cells.pkl"), "rb"))}
rel = {r["id"]: r for f in sorted(glob.glob(os.path.join(D, "relaxed_part*.pkl"))) for r in pickle.load(open(f, "rb"))}
f = glob.glob(os.path.join(HERE, "evallarge", f"gen_planar_*{PAT}.pt")); assert len(f) == 1, f
P = torch.load(f[0], weights_only=False)
G = {g.folder: g for g in torch.load(os.path.join(DISP, "data", "superset_planar_gen_v1_test.pt"), weights_only=False)}
out = []
for p in P:
    c = cells[p["folder"]]; r = rel[c["id"]]; g = G[p["folder"]]
    assert list(p["node_ids"].tolist()) == list(range(len(c["pos"])))
    d = p["disp"].numpy().astype(float)
    out.append(dict(id=c["id"], folder=c["folder"], elements=c["elements"], types=c["types"], pos0=np.asarray(c["pos"]),
                    cell0=np.asarray(c["cell"]), pos_pred=np.asarray(c["pos"]) + d, d_pred=d, d_true=g.disp.numpy(),
                    unstable=bool(g.unstable), max_disp=float(g.max_disp), cold_steps=int(r["steps"]), cold_conv=bool(r["conv"]),
                    cold_pe1=float(np.sum(r["pe1"])), pe0=float(np.sum(r["pe0"])), cold_pos1=r["pos1"], cold_cell1=r["cell1"]))
pickle.dump(dict(model=os.path.basename(f[0]), cells=out), open(os.path.join(HERE, "warm", "inputs.pkl"), "wb"), protocol=4)
print(len(out), "cells ->", os.path.join(HERE, "warm", "inputs.pkl"))
