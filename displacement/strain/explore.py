"""Exploration of the strain scan: sample systems, all defects, strains -10/-5/0/5/10.
Per defect and strain: unrelaxed reference = pristine relaxed lattice at that strain (scaled to the defect cell) with
the substitution; displacement = relaxed - reference (mean removed); decay with distance to the defect (PBC).
"""
import json
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from io_strain import defects, path, pbc_disp, read, systems  # noqa: E402

rng = np.random.default_rng(0)
S = systems(); sample = [S[i] for i in rng.choice(len(S), 25, replace=False)]
rows = []
for sy in sample:
    for case, fid, X in defects(sy):
        ini = read(path(sy, case, fid, X, 0, initial=True))
        for s in (-10, -5, 0, 5, 10):
            pri = read(path(sy, "pristine", None, None, s))
            rel = read(path(sy, case, fid, X, s))
            assert (pri["ids"] == rel["ids"]).all()
            H0, H1 = pri["cell"], rel["cell"]
            ref = (pri["pos"] - pri["origin"]) @ np.linalg.inv(H0) @ H1  # pristine lattice scaled to the defect cell
            d = pbc_disp(rel["pos"] - rel["origin"], H1, ref, H1); d -= d.mean(0)
            # distance from the defect (id from_id) in the reference, PBC
            c = ref[rel["ids"] == fid][0]
            v = (ref - c) @ np.linalg.inv(H1); v -= np.round(v); r = np.linalg.norm(v @ H1, axis=1)
            dn = np.linalg.norm(d, axis=1)
            Lhalf = 0.5 * np.linalg.norm(H1, axis=1).min()
            rows.append(dict(sys=sy, case=case, X=X, s=s, n=len(r), a=float(np.linalg.norm(H1[0]) / 3), Lhalf=float(Lhalf),
                             cell_ratio=float(np.linalg.norm(H1[0]) / np.linalg.norm(H0[0])),
                             dmax=float(dn.max()), d_def=float(dn[rel["ids"] == fid][0]),
                             frac_norm2_beyond_8_9=float((dn[r > 8.9] ** 2).sum() / max((dn ** 2).sum(), 1e-12)),
                             dmax_beyond_8_9=float(dn[r > 8.9].max()) if (r > 8.9).any() else 0.0,
                             dmed_beyond_8_9=float(np.median(dn[r > 8.9])) if (r > 8.9).any() else 0.0,
                             n_within_12_9=int((r <= 12.9).sum()),
                             dE_relax=float(rel["pe"].sum() - (ini["pe"].sum() if s == 0 else np.nan)),
                             init_vs_ref0=float(np.abs(pbc_disp(ini["pos"] - ini["origin"], ini["cell"], pri["pos"] - pri["origin"], pri["cell"])).max()) if s == 0 else np.nan))
json.dump(rows, open("explore.json", "w"))
import pandas as pd  # noqa: E402
df = pd.DataFrame(rows)
print(len(df), "defect-strain rows from", len(sample), "systems")
print(df.groupby("s")[["dmax", "d_def", "frac_norm2_beyond_8_9", "dmax_beyond_8_9", "dmed_beyond_8_9", "cell_ratio", "n_within_12_9", "Lhalf"]].median().round(4))
print(df.groupby("X")[["dmax", "frac_norm2_beyond_8_9"]].median().round(3))
print("dmax quantiles", df.dmax.quantile([.5, .9, .99]).round(3).to_dict(), " >1A:", (df.dmax > 1).mean())
print("init vs pristine p0 max dev", df.init_vs_ref0.max(), "relax energy at s=0 median", df.dE_relax.median())
