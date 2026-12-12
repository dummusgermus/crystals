"""Scalar table of all strain graphs (.venv): python displacement/strain/table.py -> strain/table.json"""
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def rows(f):
    out = []
    for g in torch.load(f, weights_only=False):
        d = g.disp.norm(dim=-1); far = g.dist > 8.9
        out.append(dict(system=g.system, A=g.element_a, B=g.element_b, X=g.element_x, site=g.site, s=int(g.strain),
                        case=g.defect_key, unstable=bool(g.unstable), dmax=float(g.max_disp), e_def=float(g.e_def),
                        e_def0=float(g.e_def0), e_def_frozen=float(g.e_def_frozen), erel=float((g.pe1 - g.pe0).sum()),
                        far_frac=float((d[far] ** 2).sum() / max(float((d ** 2).sum()), 1e-12)), conv=bool(g.relax_conv),
                        cell_dvol=float(g.cell_dvol), stress0=g.stress0.view(-1).tolist(), stress_pri=g.stress_pristine.view(-1).tolist()))
    return out


if __name__ == "__main__":
    R = []
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(rows, sorted(glob.glob(os.path.join(HERE, "graphs", "*.pt")))):
            R += r
    json.dump(R, open(os.path.join(HERE, "table.json"), "w"))
    print(len(R))
