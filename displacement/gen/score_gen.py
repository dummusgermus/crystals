"""Score the production unified ensemble on the generated point-defect data (gen_v1: 593 compounds the
production model never saw) and summarise label QC.

    python displacement/predict_disp.py displacement/data/superset_point_gen_v1.pt displacement/gen_data/pred_gen_v1.pt
    python displacement/gen/score_gen.py [superset] [preds]      -> gen_data/score_<preds name>.{md,json}

Metrics as train_disp.py: r_disp = per-structure ||d_pred - d_true|| / ||d_true|| over atoms within 8.9 A of the
defect, median over stable, moving (non-pristine) structures; energy = median |E_pred - dE| / |dE| (|dE| > 1 meV)
against the full-cell ΔE (dE_total, full-precision GRACE energies; = the exact-label convention).
QC buckets: stable (builder flag: far-field median displacement <= 0.05 A), and the ΔE < -5 eV cells.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
R_EVAL = 8.9


def main():
    sup = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DISP, "data", "superset_point_gen_v1.pt")
    prd = sys.argv[2] if len(sys.argv) > 2 else os.path.join(DISP, "gen_data", "pred_gen_v1.pt")
    G = torch.load(sup, weights_only=False); P = torch.load(prd, weights_only=False)
    gen = {}
    for f in os.listdir(os.path.join(DISP, "gen_data", "gen_v1", "SIMULATIONS")):
        j = os.path.join(DISP, "gen_data", "gen_v1", "SIMULATIONS", f, "gen.json")
        if os.path.isfile(j):
            gen[f] = json.load(open(j))
    rows = []
    for g, p in zip(G, P):
        assert g.folder == p["folder"]
        ids = p["node_ids"]; m = g.dist[ids] <= R_EVAL + 1e-6
        y = g.disp[ids][m]; d = p["disp"][m]
        null = g.defect_key.split("-")[1] == g.defect_key.split("-")[2]
        runs = gen.get(g.folder, {}).get("cells", {}).get(g.defect_key, {}).get("runs", [])
        conv = any(r["conv"] for r in runs) if runs else True
        r = float((d - y).norm(dim=-1).pow(2).sum().sqrt() / y.norm(dim=-1).pow(2).sum().sqrt().clamp(min=1e-12))
        rows.append(dict(folder=g.folder, key=g.defect_key, null=null, unstable=bool(g.unstable), conv=conv,
                         dE=float(g.dE_total), e_pred=float(p["e_relax"]), r=r,
                         far=float(g.far_disp_median), maxd=float(y.norm(dim=-1).max()) if len(y) else 0.0))

    def summ(sel, name):
        s = [x for x in rows if sel(x) and not x["null"]]
        if not s:
            return dict(name=name, n=0)
        r = np.array([x["r"] for x in s]); t = np.array([x["dE"] for x in s]); e = np.array([x["e_pred"] for x in s])
        big = np.abs(t) > 1e-3
        return dict(name=name, n=len(s), r_disp=float(np.median(r)), r_disp_mean=float(np.mean(r)),
                    e_rel=float(np.median(np.abs(e - t)[big] / np.abs(t[big]))), e_mae=float(np.mean(np.abs(e - t))),
                    dE_median=float(np.median(t)))

    nd = [x for x in rows if not x["null"]]
    qc = dict(graphs=len(rows), antisite=len(nd), unstable=sum(x["unstable"] for x in nd),
              no_converged_seed=sum(not x["conv"] for x in nd),
              dE_lt_m5=sum(x["dE"] < -5 for x in nd), dE_lt_m5_unstable=sum(x["dE"] < -5 and x["unstable"] for x in nd),
              stable_and_conv=sum(not x["unstable"] and x["conv"] for x in nd),
              stable_dE_lt_m5=sum(not x["unstable"] and x["dE"] < -5 for x in nd),
              pristine_unstable=sum(x["unstable"] for x in rows if x["null"]))
    S = [summ(lambda x: not x["unstable"], "stable (builder flag)"),
         summ(lambda x: not x["unstable"] and x["conv"], "stable + converged"),
         summ(lambda x: not x["unstable"] and x["conv"] and x["key"].endswith("8a"), "  8a antisite"),
         summ(lambda x: not x["unstable"] and x["conv"] and x["key"].endswith("16d"), "  16d antisite"),
         summ(lambda x: True, "all antisites (incl. unstable)")]
    L = [f"# Production unified ensemble on {os.path.basename(sup)}", "",
         "QC: " + ", ".join(f"{k} {v}" for k, v in qc.items()), "",
         "| subset | n | r_disp (median) | r_disp (mean) | ΔE median rel. err | ΔE MAE (eV) | median ΔE (eV) |",
         "|---|---|---|---|---|---|---|"]
    for s in S:
        if s["n"]:
            L.append(f"| {s['name']} | {s['n']} | {s['r_disp']:.3f} | {s['r_disp_mean']:.3f} | {100 * s['e_rel']:.1f}% | "
                     f"{s['e_mae']:.3f} | {s['dE_median']:.3f} |")
    out = os.path.join(DISP, "gen_data", "score_" + os.path.basename(prd).replace("pred_", "").replace(".pt", ""))
    open(out + ".md", "w").write("\n".join(L) + "\n")
    json.dump(dict(qc=qc, subsets=S, rows=rows), open(out + ".json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
