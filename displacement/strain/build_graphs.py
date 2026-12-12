"""Stage B (.venv): strain-scan graphs in the superset point format, full periodic cell (648 atoms).
    python displacement/strain/build_graphs.py [--workers 16]  -> displacement/strain/graphs/<system>.pt  (list of Data)
Per defect x strain (from stage A, strain/sp/<system>.pkl):
  nodes      all 648 atoms; edges = neighbour shells <= 3 (r <= 6 A at 0 % strain); topology and ring counts computed
             once per system on the pristine lattice (strained cells are the exactly scaled lattice; checked)
  type       SITE type (1 = A, 2 = B; the substituent X keeps the type of the site it occupies); z = real element
  pe0, force0  GRACE-2L-SMAX-large single point of the unrelaxed cell (the labels' potential)
  disp       relaxed - unrelaxed, fractional change mapped with the strained cell, mean removed (periodic gauge)
             relaxed = OUR GRACE-SMAX relaxation at fixed strain, in the pristine strained cell (strain/relaxed_fc, fmax 0.005).
             The colleague's strained cells are the 0 %-relaxed structure scaled homogeneously, not relaxed (e_def_frozen), and
             his defect box was relaxed at 0 % (cell1 / cell_eps / e_def_cell1 = relaxed in that cell, for comparison)
  pe1        per-atom energy of our relaxed cell
  far-field / extra: strain, element_x, site, e_pristine (sum pe of the pristine cell at that strain),
             stress0 / stress1 / stress_pristine (eV/A^3; stress1 from the dump yaml), dE_total = sum pe1 - sum pe0,
             e_def = E(relaxed defect) - E(pristine) (the colleague's delta_vs_pristine)
  full_cell = True, loss_all = True (loss on every atom, also the far field), unstable = max|d| > 1 A
"""
import argparse
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch_geometric.data import Data

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); sys.path.insert(0, DISP)
from build_superset import SYMBOL_TO_Z, cycle_counts, neighbour_list, shell_ranks, shell_thresholds  # noqa: E402

R_EDGE, MAX_SHELL = 6.0, 3
BAR = 1e5 / 1.602176634e11  # 1 bar in eV/A^3 (1 eV/A^3 = 160.2 GPa)


def topology(pos, cell):
    n = len(pos); nodes = np.arange(n)
    src, dst, vec = neighbour_list(pos, cell, nodes, R_EDGE)
    dist = np.linalg.norm(vec, axis=1); rank = shell_ranks(src, dist)
    k = rank <= MAX_SHELL
    src, dst, vec, dist, rank = src[k], dst[k], vec[k], dist[k], rank[k]
    thr = shell_thresholds(pos, cell, nodes)
    return dict(src=src, dst=dst, vec=vec, dist=dist, rank=rank, cyc2=cycle_counts(pos, cell, nodes, thr[2]),
                cyc3=cycle_counts(pos, cell, nodes, thr[3]))


def pbc_rel(pos, cell, c):
    f = (pos - c) @ np.linalg.inv(cell); f -= np.round(f)
    return f @ cell


def build_system(f):
    R = pickle.load(open(f, "rb")); sy, A, B = R["system"], R["A"], R["B"]
    RX = pickle.load(open(os.path.join(HERE, "relaxed_fc", f"{sy}.pkl"), "rb"))  # fixed strain: pristine strained cell
    RX0 = pickle.load(open(os.path.join(HERE, "relaxed", f"{sy}.pkl"), "rb"))  # in the colleague's defect cell (info)
    P0 = R["pristine"][0]; T = P0["type"].astype(int)
    top = topology(P0["pos"].astype(np.float64), P0["cell"])
    t = lambda a, dt=torch.float: torch.tensor(np.asarray(a), dtype=dt)  # noqa: E731
    out = []
    for D in R["defects"]:
        k = D["from_id"] - 1; X = D["X"]
        z = np.array([SYMBOL_TO_Z[A] if x == 1 else SYMBOL_TO_Z[B] for x in T]); z[k] = SYMBOL_TO_Z[X]
        assert (D["site"] == "A") == (T[k] == 1), (sy, D["case"])
        is_def = np.zeros(len(T)); is_def[k] = 1.0
        for s, r in sorted(D["strains"].items()):
            x = RX.get((D["case"], s))
            if x is None:
                continue
            P = R["pristine"][s]; H = P["cell"]; pos0 = P["pos"].astype(np.float64)
            # the colleague relaxed the box at 0 % per defect (variable cell, up to ~1 % and shear), then scaled it: the
            # defect cell differs from the pristine cell. disp is fractional (homogeneous part removed); the homogeneous
            # part is kept as cell_eps = H^-1 H1 - I (row-vector convention), the defect's relaxation strain (far field)
            H1 = np.asarray(RX0[(D["case"], s)]["cell"], dtype=np.float64); eps = np.linalg.solve(H, H1) - np.eye(3)
            e_cell1 = float(np.asarray(RX0[(D["case"], s)]["pe1"]).sum())  # relaxed in the colleague's (box-relaxed, scaled) cell
            e_frozen = float(r["pe1"].sum())
            r = dict(r, pos1=x["pos1"], cell1=H, pe1=np.asarray(x["pe1"], dtype=np.float64))
            fac = np.linalg.norm(H[0]) / np.linalg.norm(P0["cell"][0])
            fr = r["pos1"] @ np.linalg.inv(r["cell1"]) - pos0 @ np.linalg.inv(H); fr -= np.round(fr)
            d = fr @ H; d -= d.mean(0)
            rel = pbc_rel(pos0, H, pos0[k]); dist = np.linalg.norm(rel, axis=1)
            dmax = float(np.linalg.norm(d, axis=1).max())
            e_pri = float(P["pe"].sum())
            g = Data(num_nodes=len(T), type=t(T, torch.long), z=t(z, torch.long), pe0=t(r["pe0"]), pe1=t(r["pe1"]),
                     force0=t(r["f0"]), dvec=t(rel), dist=t(dist), is_defect=t(is_def), disp=t(d),
                     cyc_k2=t(top["cyc2"]), cyc_k3=t(top["cyc3"]),
                     edge_index=t(np.stack([top["src"], top["dst"]]), torch.int32), edge_vec=t(top["vec"] * fac),
                     edge_dist=t(top["dist"] * fac), edge_shell=t(top["rank"], torch.int8), cell0=t(H).unsqueeze(0))
            g.rel = t(rel)
            g.domain = "point"; g.folder = f"{sy}|{D['case']}|{s:+d}"; g.system = sy
            g.element_a, g.element_b, g.element_x, g.site, g.strain = A, B, X, D["site"], int(s)
            g.defect_key = D["case"]; g.n_full = len(T); g.full_cell = True; g.loss_all = True
            g.dE_total = float(r["pe1"].sum() - r["pe0"].sum()); g.max_disp = dmax; g.unstable = bool(dmax > 1.0)
            g.far_disp_median = float(np.median(np.linalg.norm(d, axis=1)[dist > 8.9])) if (dist > 8.9).any() else 0.0
            g.e_pristine = e_pri; g.e_def = float(r["pe1"].sum()) - e_pri; g.e_def0 = float(r["pe0"].sum()) - e_pri
            g.stress0 = t(r["stress0"]).unsqueeze(0); g.stress_pristine = t(P["stress"]).unsqueeze(0)
            g.stress1_frozen = t(-np.asarray(r["stress1_yaml_bar"]) * BAR).unsqueeze(0)  # LAMMPS pressure (bar) -> ASE stress sign
            g.e_def_cell1 = e_cell1 - float(P["pe"].sum()); g.cell1 = t(H1).unsqueeze(0); g.cell_eps = t(eps).unsqueeze(0); g.cell_dvol = float(np.linalg.det(np.eye(3) + eps) - 1)
            g.e_def_frozen = e_frozen - e_pri; g.relax_conv = bool(x["conv"]); g.relax_steps = int(x["steps"])
            g.volume = float(abs(np.linalg.det(H)))
            g.particle_ids = torch.arange(1, len(T) + 1)
            out.append(g)
    torch.save(out, os.path.join(HERE, "graphs", f"{sy}.pt"))
    return sy, len(out), sum(g.unstable for g in out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "graphs"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(HERE, "sp", "*.pkl")))
    files = [f for f in files if (a.only is None or a.only in f) and not os.path.exists(os.path.join(HERE, "graphs", os.path.basename(f)[:-4] + ".pt"))]
    with ProcessPoolExecutor(a.workers) as ex:
        for sy, n, nu in ex.map(build_system, files):
            print(f"{sy}: {n} graphs, {nu} unstable", flush=True)


if __name__ == "__main__":
    main()
