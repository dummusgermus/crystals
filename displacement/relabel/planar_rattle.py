"""Relabel check, planar faults (GRACE venv): are the labels the lowest minimum, or did the relaxation from the
ideal (symmetric) cell stop in a metastable / saddle structure?

Per cell, label protocol (mixed/grace_relax.relax: c vector + positions, FIRE then LBFGS, fmax 1e-3 eV/A):
  rattle s     unrelaxed cell + Gaussian displacements (sigma 0.02 A, seed s = 0, 1)
  label+rattle relaxed label + the same kind of rattle (seed 0): an energy drop = the label was a saddle
  plain        team cells only: unrelaxed cell without rattle (ASE protocol control vs the LAMMPS labels);
               generated cells: the label run itself already is this (gen_data/planar_v1/relaxed_part*.pkl)
    python -I displacement/relabel/planar_rattle.py <team|gen> <out.pkl> --part k --nparts n
Extra restarts (only the listed cells, only 'rattle' with the given seeds; merged by analyze_planar.py):
    ... --ids relabel/extra_ids.json --seeds 2,3
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); CODE = os.path.dirname(DISP)
sys.path.insert(0, os.path.join(DISP, "mixed")); sys.path.insert(0, DISP)
from grace_relax import POT, relax  # noqa: E402
from dumpio import read_dump  # noqa: E402

SIGMA, FMAX, STEPS = 0.02, 1e-3, 3000


def team_cells():
    root_u = os.path.join(CODE, "Laves_Planar_Defects", "SIMULATIONS"); root_r = os.path.join(CODE, "Laves_Screen", "SIMULATIONS")
    for f in sorted(os.listdir(root_u)):
        fu, fr = os.path.join(root_u, f, "minimised.dump"), os.path.join(root_r, f, "minimised.dump")
        if not (os.path.isfile(fu) and os.path.isfile(fr)):
            continue
        u, r = read_dump(fu), read_dump(fr)
        els = f.split("_", 1)[0].split("-")
        yield dict(id=f, sym=[els[int(t) - 1] for t in u["type"]], pos0=u["pos"] - u["origin"], cell0=u["cell"],
                   pos1=r["pos"] - r["origin"], cell1=r["cell"], ref_pe1=float(np.sum(r["pe"])))


def gen_cells():
    D = os.path.join(DISP, "gen_data", "planar_v1")
    rel = {r["id"]: r for f in sorted(glob.glob(os.path.join(D, "relaxed_part*.pkl"))) for r in pickle.load(open(f, "rb"))}
    for c in pickle.load(open(os.path.join(D, "cells.pkl"), "rb")):
        r = rel[c["id"]]
        yield dict(id=c["folder"], sym=[c["elements"][t - 1] for t in c["types"]], pos0=np.asarray(c["pos"]), cell0=np.asarray(c["cell"]),
                   pos1=r["pos1"], cell1=r["cell1"], ref_pe1=float(np.sum(r["pe1"])), ref_pe0=float(np.sum(r["pe0"])))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("which", choices=["team", "gen"]); ap.add_argument("out")
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--ids", default=None); ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    import json
    only = set(json.load(open(a.ids))[a.which]) if a.ids else None
    from tensorpotential.calculator import TPCalculator
    from tensorpotential import constants as C
    calc = TPCalculator(POT, extra_properties=[C.PREDICT_ATOMIC_ENERGY], truncate_extras_by_natoms=True)
    cells = [c for c in (team_cells() if a.which == "team" else gen_cells()) if only is None or c["id"] in only][a.part:: a.nparts]
    t0 = time.time(); out = []
    for k, c in enumerate(cells):
        runs = []
        starts = [("rattle", 0, c["pos0"], c["cell0"]), ("rattle", 1, c["pos0"], c["cell0"]), ("label+rattle", 0, c["pos1"], c["cell1"])]
        if a.seeds:
            starts = [("rattle", int(x), c["pos0"], c["cell0"]) for x in a.seeds.split(",")]
        elif a.which == "team":
            starts.insert(0, ("plain", None, c["pos0"], c["cell0"]))
        for kind, s, pos, cell in starts:
            p = np.array(pos, float)
            if s is not None:
                p = p + np.random.default_rng([s, zlib.crc32(c["id"].encode())]).normal(0, SIGMA, p.shape)
            try:
                r = relax(calc, C, c["sym"], p, cell, FMAX, STEPS)
            except Exception as e:  # noqa: BLE001
                print("error", c["id"], kind, e, flush=True); continue
            runs.append(dict(kind=kind, seed=s, pe_start=float(r["pe0"].sum()), pe1=float(r["pe1"].sum()), pos1=r["pos1"],
                             cell1=r["cell1"], steps=r["steps"], conv=r["conv"]))
        out.append(dict(id=c["id"], n=len(c["sym"]), ref_pe1=c["ref_pe1"], ref_pe0=c.get("ref_pe0"), label_pos1=c["pos1"],
                        label_cell1=c["cell1"], pos0=c["pos0"], cell0=c["cell0"], runs=runs))
        e = {f"{x['kind']}{'' if x['seed'] is None else x['seed']}": x["pe1"] for x in runs}
        print(f"{k + 1}/{len(cells)} {c['id']} n={len(c['sym'])} label {c['ref_pe1']:.3f} | " +
              " ".join(f"{kk} {v - c['ref_pe1']:+.4f}" for kk, v in e.items()) + f" | {time.time() - t0:.0f}s", flush=True)
    pickle.dump(out, open(a.out, "wb"), protocol=4)
    print("done", len(out), "->", a.out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
