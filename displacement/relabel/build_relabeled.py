"""Relabel, stage 3 (.venv): planar supersets with the corrected labels for the changed cells.
    python displacement/relabel/build_relabeled.py -> displacement/data_rl/ (DISP_DATA_DIR for train_disp.py)
  data_rl/superset_planar.pt                 team planar, changed cells relabelled
  data_rl/superset_planar_gen_v1_{train,test}.pt   generated planar, changed cells relabelled
  data_rl/<all other data files>             symlinks to displacement/data/
Per changed cell: disp (non-affine, fractional change mapped with the initial cell, mean removed, as build_superset),
pe1 (per atom, GRACE single point), cell_change_frac, max_disp, unstable (max|d| > 1 A or |dc_z| > 0.1), dE_total;
g.relabelled = True (False elsewhere). Node order is checked against the relabel cells (pos0).
"""
import os
import pickle

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
SRC, DST = os.path.join(DISP, "data"), os.path.join(DISP, "data_rl")


def patch(graphs, best, pos0):
    n = 0
    for g in graphs:
        g.relabelled = False
        b = best.get(g.folder)
        if b is None:
            continue
        p0, H0 = pos0[g.folder]
        assert np.allclose(H0, g.cell0[0].numpy(), atol=1e-3), g.folder
        H1, p1 = b["cell1"], b["pos1"]
        s = p1 @ np.linalg.inv(H1) - p0 @ np.linalg.inv(H0); s -= np.round(s)
        d = s @ H0; d -= d.mean(0)
        # node order: the old label displacement must be reproduced from the same pos0 order up to the label change
        assert len(d) == g.num_nodes, g.folder
        dc = (H1[2] - H0[2]) @ np.linalg.inv(H0)
        g.disp = torch.tensor(d, dtype=torch.float)
        g.pe1 = torch.tensor(b["pe1"], dtype=torch.float)
        g.cell_change_frac = torch.tensor(dc, dtype=torch.float).unsqueeze(0)
        g.max_disp = float(np.linalg.norm(d, axis=1).max())
        g.unstable = bool(g.max_disp > 1.0 or abs(dc[2]) > 0.1)
        g.dE_total = float(b["pe1"].sum() - g.pe0.sum())
        g.relabelled = True; n += 1
    return n


def main():
    os.makedirs(DST, exist_ok=True)
    rel = {w: pickle.load(open(os.path.join(HERE, f"best_{w}_atoms.pkl"), "rb")) for w in ("team", "gen")}
    pos0 = {}
    for w in ("team", "gen"):
        for f in sorted(os.listdir(HERE)):
            if f.startswith(f"{w}_part") and f.endswith(".pkl"):
                for c in pickle.load(open(os.path.join(HERE, f), "rb")):
                    if c["id"] in rel[w]:
                        pos0[c["id"]] = (np.asarray(c["pos0"]), np.asarray(c["cell0"]), np.asarray(c["label_pos1"]), np.asarray(c["label_cell1"]))
    # node-order check: recompute the OLD label displacement from (pos0, label) and compare with the stored g.disp
    p0 = {k: v[:2] for k, v in pos0.items()}
    jobs = (("superset_planar.pt", "team"), ("superset_planar_gen_v1_train.pt", "gen"), ("superset_planar_gen_v1_test.pt", "gen"))
    for fn, w in jobs:
        G = torch.load(os.path.join(SRC, fn), weights_only=False)
        bad = 0
        for g in G:
            if g.folder in pos0:
                q0, H0, q1, H1 = pos0[g.folder]
                s = q1 @ np.linalg.inv(H1) - q0 @ np.linalg.inv(H0); s -= np.round(s); d = s @ H0; d -= d.mean(0)
                bad += not np.allclose(d, g.disp.numpy(), atol=2e-3)
        assert bad == 0, f"{fn}: {bad} graphs with a different node order / label"
        n = patch(G, rel[w], p0)
        torch.save(G, os.path.join(DST, fn))
        print(f"{fn}: {n} of {len(G)} relabelled, now unstable {sum(g.unstable for g in G)}", flush=True)
    for f in os.listdir(SRC):
        if f.endswith(".pt") and not os.path.exists(os.path.join(DST, f)):
            os.symlink(os.path.join(SRC, f), os.path.join(DST, f))


if __name__ == "__main__":
    main()
