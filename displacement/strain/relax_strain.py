"""Stage A2 (GRACE venv, GPU): proper relaxations of the strained defect cells.
The colleague's strained 'relaxed' cells are the 0 %-relaxed defect scaled homogeneously (not relaxed; checked: 0.0 A
change, forces up to ~0.9 eV/A at +-10 %). Here: fixed strained cell, positions only, GRACE-2L-SMAX-large,
FIRE then LBFGS to fmax FMAX. Start = the colleague's frozen structure (warm start from the scaled 0 % minimum, the
natural continuation of the 0 % relaxation); optional cold check from the unrelaxed cell (--cold k: every k-th cell).
    python -I displacement/strain/relax_strain.py --part k --nparts n [--strains -10,-8,...] -> strain/relaxed/<system>.pkl
Output per defect x strain: pos1, pe1 (per atom), steps, conv, fmax, e_frozen (colleague's energy), [cold: pos1c, pe1c, steps_c]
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
FMAX, STEPS = 0.005, 1500


def relax(calc, C, sym, pos, cell):
    from ase import Atoms
    from ase.optimize import FIRE, LBFGS
    at = Atoms(symbols=sym, positions=pos, cell=cell, pbc=True); at.calc = calc
    n = 0; conv = False
    for opt_cls, k in ((FIRE, STEPS), (LBFGS, STEPS // 3)):
        opt = opt_cls(at, logfile=None)
        conv = bool(opt.run(fmax=FMAX, steps=k)); n += opt.nsteps
        if conv:
            break
    at.get_potential_energy()
    pe = np.asarray(calc.results[C.PREDICT_ATOMIC_ENERGY]).ravel()[: len(at)].copy()
    return at.positions.copy(), pe, n, conv, float(np.linalg.norm(at.get_forces(), axis=1).max())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--strains", default=",".join(map(str, STRAINS))); ap.add_argument("--cold", type=int, default=0)
    ap.add_argument("--only", default=None); ap.add_argument("--max-defects", type=int, default=0)
    a = ap.parse_args()
    from tensorpotential.calculator import TPCalculator
    from tensorpotential import constants as C
    calc = TPCalculator(POT, extra_properties=[C.PREDICT_ATOMIC_ENERGY], truncate_extras_by_natoms=True)
    strains = [int(x) for x in a.strains.split(",")]
    os.makedirs(os.path.join(HERE, "relaxed"), exist_ok=True)
    t0 = time.time(); cnt = 0
    for sy in systems()[a.part:: a.nparts]:
        if a.only and a.only != sy:
            continue
        out_f = os.path.join(HERE, "relaxed", f"{sy}.pkl")
        done = pickle.load(open(out_f, "rb")) if os.path.exists(out_f) else {}
        A, B = sy.split("-")[:2]
        for di, (case, fid, X) in enumerate(defects(sy)):
            if a.max_defects and di >= a.max_defects:
                break
            for s in strains:
                key = (case, s)
                if key in done or not os.path.exists(path(sy, case, fid, X, s)):
                    continue
                r = read(path(sy, case, fid, X, s)); P = read(path(sy, "pristine", None, None, s))
                sym = [A if t == 1 else B for t in P["type"]]; sym[fid - 1] = X
                t1 = time.time()
                pos1, pe1, n, conv, fm = relax(calc, C, sym, r["pos"] - r["origin"], r["cell"])
                rec = dict(pos1=pos1, pe1=pe1.astype(np.float32), steps=n, conv=conv, fmax=fm, e_frozen=float(r["pe"].sum()),
                           cell=r["cell"], sec=time.time() - t1)
                cnt += 1
                if a.cold and cnt % a.cold == 0:
                    p1, e1, nc, cc, _ = relax(calc, C, sym, P["pos"] - P["origin"], r["cell"])
                    rec.update(pos1c=p1, pe1c=e1.astype(np.float32), steps_c=nc, conv_c=cc)
                done[key] = rec
            pickle.dump(done, open(out_f + ".tmp", "wb"), protocol=4); os.replace(out_f + ".tmp", out_f)
            v = [done[(case, s)] for s in strains if (case, s) in done]
            print(f"{sy} {case}: {len(v)} strains, steps median {np.median([x['steps'] for x in v]):.0f}, "
                  f"dE(relaxed-frozen) at extremes {[round(float(x['pe1'].sum()) - x['e_frozen'], 3) for x in (v[0], v[-1])]} | "
                  f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
