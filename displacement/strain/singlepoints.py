"""Stage A (GRACE venv, GPU): inputs for the strain-scan graphs.
For every system / defect / strain s in -10..10 %:
  unrelaxed  = pristine lattice at strain s (pristine dump) with atom from_id replaced by X  -> GRACE-2L-SMAX-large
               single point: per-atom energy pe0, forces f0, stress (the model inputs; labels come from the same potential)
  relaxed    = the colleague's relaxed dump (positions, per-atom pe1), cell, stress from the .yaml (pxx.. in bar)
Pristine cells: energy and stress at every strain (reference for the defect energy and the defect-induced stress).
Check: GRACE energy of the relaxed dump vs its stored pe (same potential?) for s in {-10, 0, 10}; max |F| there (fmax 0.02).
    python -I displacement/strain/singlepoints.py --part k --nparts n  -> displacement/strain/sp/<system>.pkl
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from io_strain import STRAINS, defects, path, read, systems  # noqa: E402

POT = "/work/log1/erik.mueller/.grace/.cache/grace/GRACE-2L-SMAX-large"
EL_TYPE = None


def yaml_stress(p):
    v = {}
    for ln in open(p + ".yaml"):
        ln = ln.strip().lstrip("- ")
        if ":" in ln:
            k, x = ln.split(":", 1)
            try:
                v[k.strip()] = float(x)
            except ValueError:
                pass
    return np.array([[v["pxx"], v["pxy"], v["pxz"]], [v["pxy"], v["pyy"], v["pyz"]], [v["pxz"], v["pyz"], v["pzz"]]]), v["pe"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()
    from ase import Atoms
    from tensorpotential.calculator import TPCalculator
    from tensorpotential import constants as C
    calc = TPCalculator(POT, extra_properties=[C.PREDICT_ATOMIC_ENERGY], truncate_extras_by_natoms=True)
    os.makedirs(os.path.join(HERE, "sp"), exist_ok=True)

    def sp(sym, pos, cell):
        at = Atoms(symbols=sym, positions=pos, cell=cell, pbc=True); at.calc = calc
        f = at.get_forces().copy(); st = at.get_stress(voigt=False).copy()  # eV/A^3, ASE sign (positive = tensile)
        pe = np.asarray(calc.results[C.PREDICT_ATOMIC_ENERGY]).ravel()[: len(at)].copy()
        return pe, f, st

    t0 = time.time()
    for sy in systems()[a.part:: a.nparts]:
        out_f = os.path.join(HERE, "sp", f"{sy}.pkl")
        if os.path.exists(out_f):
            continue
        A, B = sy.split("-")[:2]
        pri = {}
        for s in STRAINS:
            d = read(path(sy, "pristine", None, None, s)); st_y, _ = yaml_stress(path(sy, "pristine", None, None, s))
            sym = [A if t == 1 else B for t in d["type"]]
            pe, f, st = sp(sym, d["pos"] - d["origin"], d["cell"])
            pri[s] = dict(pos=(d["pos"] - d["origin"]).astype(np.float32), cell=d["cell"], type=d["type"], pe=pe, stress=st,
                          stress_yaml_bar=st_y, pe_dump=d["pe"], fmax=float(np.abs(f).max()))
        res = dict(system=sy, A=A, B=B, pristine=pri, defects=[])
        for case, fid, X in defects(sy):
            site = case.rsplit("_", 1)[1]
            dd = dict(case=case, from_id=fid, X=X, site=site, strains={})
            for s in STRAINS:
                p = path(sy, case, fid, X, s)
                if not os.path.exists(p):
                    continue
                r = read(p); st_y, pe_y = yaml_stress(p)
                P = pri[s]; assert (r["ids"] == np.arange(1, len(r["ids"]) + 1)).all()
                sym = [A if t == 1 else B for t in P["type"]]; k = fid - 1; sym[k] = X
                pe0, f0, st0 = sp(sym, P["pos"], P["cell"])
                rec = dict(pe0=pe0.astype(np.float32), f0=f0.astype(np.float32), stress0=st0,
                           pos1=(r["pos"] - r["origin"]).astype(np.float64), cell1=r["cell"], pe1=r["pe"].astype(np.float32),
                           type1=r["type"], stress1_yaml_bar=st_y)
                if s in (-10, 0, 10):  # same potential? relaxed?
                    pe_c, f_c, st_c = sp(sym, r["pos"] - r["origin"], r["cell"])
                    rec.update(check_dE=float(pe_c.sum() - r["pe"].sum()), check_fmax=float(np.linalg.norm(f_c, axis=1).max()),
                               stress1=st_c)
                dd["strains"][s] = rec
            if s == 0 or True:
                ini = path(sy, case, fid, X, 0, initial=True)
                if os.path.exists(ini):
                    dd["initial_pe_dump"] = float(read(ini)["pe"].sum())
            res["defects"].append(dd)
        pickle.dump(res, open(out_f, "wb"), protocol=4)
        n = sum(len(d["strains"]) for d in res["defects"])
        chk = [v["check_dE"] for d in res["defects"] for v in d["strains"].values() if "check_dE" in v]
        print(f"{sy}: {len(res['defects'])} defects, {n} cells, check |dE| max {max(map(abs, chk)) if chk else float('nan'):.2e} eV | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
