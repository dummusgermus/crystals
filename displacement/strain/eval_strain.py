"""Score predictions (predict_disp.py format) on strain-scan graphs.
    python displacement/strain/eval_strain.py <graphs.pt> <preds.pt> [<preds.pt> ...] --name <tag>
      -> strain/eval/<tag>.json (per graph rows) and a printed summary
Per stable graph: r_disp over all atoms, near field (dist <= 8.9 A, what the team model was trained on) and far field
(> 8.9 A); summaries exclude max|d| > 1 A, collective cells and cells on an unstable strained host; relaxation energy (sum pe1 - pe0) error; defect energy E_def(s) = [E0_def(s) - E_pristine(s)] (GRACE single
point, known) + predicted relaxation energy, vs the true E_def(s) (= the colleague's delta_vs_pristine); per defect the
slope dE_def/ds over the strain scan (a far-field / elastic quantity: the defect's relaxation volume).
Several preds files = an ensemble (mean).
"""
import argparse
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def rows_for(G, Ps):
    hf = os.path.join(HERE, "host_unstable.json")  # pristine_stability.py: strained host lattice not a minimum
    host = json.load(open(hf)) if os.path.exists(hf) else {}
    rows = []
    for k, g in enumerate(G):
        ps = [P[k] for P in Ps]; assert all(p["folder"] == g.folder for p in ps)
        ids = ps[0]["node_ids"]; assert len(ids) == g.num_nodes
        pred = torch.stack([p["disp"] for p in ps]).mean(0); y = g.disp
        er = float(np.mean([float(p["e_relax"]) for p in ps]))
        near = g.dist <= 8.9 + 1e-6; far = ~near
        rn = lambda m: float((pred[m] - y[m]).norm() / max(float(y[m].norm()), 1e-9))  # noqa: E731
        e_true_relax = float((g.pe1 - g.pe0).sum())
        yy = y.norm(dim=-1) ** 2; far_frac = float(yy[far].sum() / max(float(yy.sum()), 1e-12))
        # excluded from the summaries: max|d| > 1 A (rearranging) or collective (> 50 % of |d|^2 beyond 8.9 A: the strained
        # host lattice gives way, not a defect property)
        rows.append(dict(folder=g.folder, system=g.system, X=g.element_x, site=g.site, s=g.strain,
                         unstable=bool(g.unstable) or far_frac > 0.5 or host.get(f"{g.system}|{g.strain}", False), host_unstable=host.get(f"{g.system}|{g.strain}", False), rearr=bool(g.unstable), collective=(not g.unstable) and far_frac > 0.5,
                         far_frac=far_frac,
                         dmax=float(g.max_disp), r=rn(slice(None)), r_near=rn(near), r_far=rn(far) if far.any() else np.nan,
                         far_rms_true=float(y[far].norm(dim=-1).pow(2).mean().sqrt()) if far.any() else np.nan,
                         far_rms_pred=float(pred[far].norm(dim=-1).pow(2).mean().sqrt()) if far.any() else np.nan,
                         erel_true=e_true_relax, erel_pred=er, e_def=float(g.e_def), e_def_pred=float(g.e_def0) + er,
                         e_def0=float(g.e_def0), e_def_frozen=float(getattr(g, "e_def_frozen", np.nan))))
    return rows


def summary(rows, name):
    st = [r for r in rows if not r["unstable"]]
    med = lambda k, s=st: float(np.nanmedian([r[k] for r in s])) if s else np.nan  # noqa: E731
    fail = lambda s: float(np.mean([r["r"] > 0.3 for r in s])) if s else np.nan  # noqa: E731
    out = dict(name=name, n=len(rows), n_stable=len(st), n_collective=sum(r.get("collective", False) for r in rows), r=med("r"), r_near=med("r_near"), r_far=med("r_far"), fail=fail(st),
               erel_mae=float(np.mean([abs(r["erel_pred"] - r["erel_true"]) for r in st])),
               erel_rel=float(np.median([abs(r["erel_pred"] - r["erel_true"]) / max(abs(r["erel_true"]), 1e-3) for r in st])),
               edef_mae=float(np.mean([abs(r["e_def_pred"] - r["e_def"]) for r in st])),
               edef_mae_unrelaxed=float(np.mean([abs(r["e_def0"] - r["e_def"]) for r in st])),
               edef_mae_frozen=float(np.nanmean([abs(r["e_def_frozen"] - r["e_def"]) for r in st])))
    # baseline "0 % relaxation for every strain": E0_def(s) + relaxation energy at 0 % (the information of the raw scan)
    r0 = {r["folder"].rsplit("|", 1)[0]: r["erel_true"] for r in st if r["s"] == 0}
    for r in st:
        r["e_def_r0"] = r["e_def0"] + r0.get(r["folder"].rsplit("|", 1)[0], np.nan)
    out["edef_mae_r0"] = float(np.nanmean([abs(r["e_def_r0"] - r["e_def"]) for r in st]))
    # slope of E_def(s) per defect (stable at all strains used), central fit over -5..5 %
    by = {}
    for r in st:
        by.setdefault(r["folder"].rsplit("|", 1)[0], []).append(r)
    sl_t, sl_p, sl_f, sl_0 = [], [], [], []
    for k, v in by.items():
        v = [r for r in v if -5 <= r["s"] <= 5]
        if len(v) >= 5:
            s = np.array([r["s"] for r in v], float)
            fit = lambda k: np.polyfit(s, [r[k] for r in v], 1)[0]  # noqa: E731
            sl_t.append(fit("e_def")); sl_p.append(fit("e_def_pred")); sl_f.append(fit("e_def_frozen")); sl_0.append(fit("e_def0"))
    if sl_t:
        sl_t = np.array(sl_t); r2 = lambda q: float(1 - np.sum((np.array(q) - sl_t) ** 2) / np.sum((sl_t - sl_t.mean()) ** 2))  # noqa: E731
        out.update(slope_mae=float(np.mean(np.abs(np.array(sl_p) - sl_t))), slope_r2=r2(sl_p), slope_n=len(sl_t),
                   slope_mae_frozen=float(np.nanmean(np.abs(np.array(sl_f) - sl_t))), slope_r2_frozen=r2(sl_f),
                   slope_mae_unrelaxed=float(np.mean(np.abs(np.array(sl_0) - sl_t))), slope_r2_unrelaxed=r2(sl_0),
                   slope_true_std=float(sl_t.std()))
    out["by_X"] = {x: dict(n=len(s), r=med("r", s), fail=fail(s)) for x in sorted({r["X"] for r in st}) for s in [[r for r in st if r["X"] == x]]}
    out["by_strain"] = {int(t): dict(r=med("r", s), fail=fail(s)) for t in sorted({r["s"] for r in st}) for s in [[r for r in st if r["s"] == t]]}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("graphs"); ap.add_argument("preds", nargs="+"); ap.add_argument("--name", required=True)
    a = ap.parse_args()
    G = torch.load(a.graphs, weights_only=False); Ps = [torch.load(p, weights_only=False) for p in a.preds]
    rows = rows_for(G, Ps); S = summary(rows, a.name)
    os.makedirs(os.path.join(HERE, "eval"), exist_ok=True)
    json.dump(dict(summary=S, rows=rows), open(os.path.join(HERE, "eval", f"{a.name}.json"), "w"))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in S.items() if not k.startswith("by_")}))


if __name__ == "__main__":
    main()
