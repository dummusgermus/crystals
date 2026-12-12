"""INVALID for the 30.11 production: it is trained on ALL generated compounds (tasks_final_full.txt uses the full
gen supersets), so the gen test sets are not held out (AUC ~0.99 only reflects unstable cells vs training cells).
Usable only with an ensemble whose training excluded these compounds (e.g. the team's new data as the test set).
Does the 4-member production ensemble flag its failures?
Per structure: ensemble mean of the members, r_disp, fail = r > 0.3 or builder-unstable; uncertainty = RMS
deviation of the members from their mean (A, over the scored atoms). AUC and the catch rate when the top x% most
uncertain structures are flagged, for the 4 members, the 2 PaiNN, the 2 DefiNet.
    python displacement/failure/prod4_flag.py -> failure/prod4/REPORT.md
"""
import glob
import os

import numpy as np
import torch
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); O = os.path.join(HERE, "prod4")
SETS = (("gen_antisite", "superset_point_gen_v1_test.pt"), ("gen_vac", "superset_point_gen_v1_vac_test.pt"),
        ("gen_planar", "superset_planar_gen_v1_test.pt"))


def auc(score, lab):
    lab = np.asarray(lab, bool); r = rankdata(score)
    n1, n0 = lab.sum(), (~lab).sum()
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    rows = []
    for n, f in SETS:
        G = torch.load(os.path.join(DISP, "data", f), weights_only=False)
        mem = sorted(glob.glob(os.path.join(O, f"{n}_*.pt")))
        assert len(mem) == 4, mem
        P = [torch.load(m, weights_only=False) for m in mem]
        kind = ["painn" if "_painn_" in m else "definet" for m in mem]
        for k, g in enumerate(G):
            ids = P[0][k]["node_ids"]; assert all(p[k]["folder"] == g.folder for p in P)
            y = g.disp[ids]
            m = (g.dist[ids] <= 8.9 + 1e-6) if g.domain == "point" else torch.ones(len(ids), dtype=torch.bool)
            D = torch.stack([p[k]["disp"][m] for p in P]); Y = y[m]
            if float(Y.norm(dim=-1).max()) < 1e-4:
                continue
            row = dict(set=n, unstable=bool(g.unstable), d_max=float(Y.norm(dim=-1).max()))
            for name, sel in (("all4", [0, 1, 2, 3]), ("painn2", [i for i in range(4) if kind[i] == "painn"]),
                              ("definet2", [i for i in range(4) if kind[i] == "definet"])):
                Ds = D[sel]; pm = Ds.mean(0)
                row[f"r_{name}"] = float((pm - Y).norm() / Y.norm())
                row[f"u_{name}"] = float(((Ds - pm) ** 2).sum(-1).mean().sqrt())
            rows.append(row)
    L = ["# Failure flag of the 4-member production ensemble (new compounds, held out from production)", "",
         "fail = r_disp of the ensemble used > 0.3 or builder-unstable; flag = the x% structures with the largest member spread.", "",
         "| set | members | n | fail rate | AUC | caught when flagging 20% / 30% / 50% | fail rate of the unflagged 70% |", "|---|---|---|---|---|---|---|"]
    for n in ("gen_antisite", "gen_vac", "gen_planar", "all"):
        s = [r for r in rows if n == "all" or r["set"] == n]
        for name in ("all4", "painn2", "definet2"):
            fail = np.array([r[f"r_{name}"] > 0.3 or r["unstable"] for r in s]); u = np.array([r[f"u_{name}"] for r in s])
            order = np.argsort(-u); cat = []
            for q in (0.2, 0.3, 0.5):
                top = order[: int(round(q * len(s)))]; cat.append(fail[top].sum() / max(fail.sum(), 1))
            rest = order[int(round(0.3 * len(s))):]
            L.append(f"| {n} | {name} | {len(s)} | {fail.mean():.0%} | {auc(u, fail):.2f} | {cat[0]:.0%} / {cat[1]:.0%} / {cat[2]:.0%} | {fail[rest].mean():.0%} |")
    open(os.path.join(O, "REPORT.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
