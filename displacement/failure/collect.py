"""Failure analysis, stage 1: one row per held-out structure with labels, chemistry, errors and seed disagreement.

Model: the current production recipe (team + generated antisites + vacancies + generated planar faults; runs_full
`dfrecipe_genv1_vac_pl`), as a 2-member ensemble (seed 0 + seed 1) per union split. Every structure is scored by a
model that never saw its compound:
  team compounds   train_disp test items of the 3 union splits (first split that has the compound in test)
  new compounds    the 119 held-out generated compounds (gen_data/evalfull predictions, split 0)
ALL structures are kept, including builder-unstable cells and pristine (null) cells: in use nobody knows in advance
which cell will rearrange.

    python displacement/failure/collect.py   -> displacement/failure/table.pt  (list of dicts)

Per row: set (team / new), kind (antisite_8a, antisite_16d, vacancy_8a, vacancy_16d, pristine, planar, mixed_<pos>),
compound, A, B, seq, chemistry (radius ratio, electronegativity difference, groups, rows, element counts in the data),
label stats (|d| norm, max |d|, defect-atom |d|, dE, unstable, null, off-centre), errors of the ensemble (r_disp,
cosine, norm ratio, near/far r, energy rel./signed), per-seed r, seed disagreement (displacement, energy), and
binned per-distance error / signal sums.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); CODE = os.path.dirname(DISP)
sys.path.insert(0, DISP)
PRE = "joint_painn_rt8.9_buf4_k3_hk3_base+cyc+force_st1_eqvF_l1_norm_std_ema_nodf_ew0.3_uni_mx_eh_dfrecipe_genv1_vac_pl"
EV = os.path.join(DISP, "gen_data", "evalfull")
BINS = np.arange(0, 13.0, 1.0)  # distance bins (A) for error profiles
E = json.load(open(os.path.join(CODE, "element_properties.json")))["elements"]


def point_kind(key):
    p = key.split("-")
    if "--1-" in key:
        return f"vacancy_{p[-1]}"
    t_old, t_new = p[1], p[2]  # <id>-<old type>-<new type>-<site>
    return "pristine" if t_old == t_new else f"antisite_{p[-1]}"


def chem(A, B, counts):
    a, b = E.get(A, {}), E.get(B, {})
    f = lambda d, k: d.get(k, np.nan)  # noqa: E731
    return dict(r_ratio=f(a, "atomic_radius") / f(b, "atomic_radius"), d_en=f(b, "electronegativity") - f(a, "electronegativity"),
                group_a=f(a, "group"), group_b=f(b, "group"), row_a=f(a, "row"), row_b=f(b, "row"),
                n_a=counts.get(A, 0) - 1, n_b=counts.get(B, 0) - 1)


def scores(p0, p1, y, dist, mask, e0, e1, et):
    """Ensemble (mean of two seeds) errors over the mask atoms + seed disagreement + distance profile."""
    pe = 0.5 * (p0 + p1)
    P, P0, P1, Y, D = pe[mask], p0[mask], p1[mask], y[mask], dist[mask]
    ny = float(Y.norm()); npred = float(P.norm())
    out = dict(n_atoms=int(mask.sum()), d_norm=ny, d_max=float(Y.norm(dim=-1).max()) if len(Y) else 0.0,
               pred_norm=npred, pred_max=float(P.norm(dim=-1).max()) if len(P) else 0.0)
    null = out["d_max"] < 1e-4
    out["null"] = bool(null)
    if not null:
        out["r"] = float((P - Y).norm() / ny)
        out["r_s0"] = float((P0 - Y).norm() / ny); out["r_s1"] = float((P1 - Y).norm() / ny)
        out["cos"] = float((P * Y).sum() / max(npred * ny, 1e-12))
        out["norm_ratio"] = npred / ny
        # error not explained by a pure rescaling: the part orthogonal to the true field
        a = float((P * Y).sum()) / ny ** 2
        out["r_shape"] = float((P - a * Y).norm() / ny); out["r_scale"] = abs(a - 1)
        near = D <= 4.0
        for nm, m in (("near", near), ("far", ~near)):
            s = float(Y[m].norm())
            out[f"r_{nm}"] = float((P[m] - Y[m]).norm() / s) if s > 1e-6 else np.nan
            out[f"share_err_{nm}"] = float((P[m] - Y[m]).norm() ** 2 / max(float((P - Y).norm() ** 2), 1e-18))
    out["u_disp"] = float((P0 - P1).norm())               # A
    out["u_rel"] = float((P0 - P1).norm() / max(npred, 1e-6))
    # profile: squared error / squared signal per distance bin (all atoms of the view, not only the mask)
    idx = np.clip(np.digitize(dist.numpy(), BINS) - 1, 0, len(BINS) - 1)
    err2 = ((pe - y) ** 2).sum(-1).numpy(); sig2 = (y ** 2).sum(-1).numpy()
    out["prof_err2"] = np.bincount(idx, err2, len(BINS)); out["prof_sig2"] = np.bincount(idx, sig2, len(BINS))
    out["prof_n"] = np.bincount(idx, minlength=len(BINS))
    if e0 is not None:
        ep = 0.5 * (e0 + e1)
        out.update(e_true=et, e_pred=ep, e_err=ep - et, u_e=abs(e0 - e1),
                   e_rel=abs(ep - et) / abs(et) if abs(et) > 1e-3 else np.nan)
    return out


def team_rows(counts):
    rows, seen = [], set()
    for k in range(3):
        a, b = [torch.load(os.path.join(DISP, "runs_full", "preds", f"{PRE}_s{s}_sp{k}.pt"), weights_only=False,
                           map_location="cpu")["test"] for s in (0, 1)]
        for x, z in zip(a, b):
            key = (x["folder"], x["key"], x["dom"])
            assert key == (z["folder"], z["key"], z["dom"])
            if key in seen:
                continue
            seen.add(key)
            dom = x["dom"]
            comp = x["folder"][4:] if dom == 0 else x["folder"].split("_")[0]
            A, B = comp.split("-")
            kind = point_kind(x["key"]) if dom == 0 else ("planar" if dom == 1 else f"mixed_{x['key']}")
            r = dict(set="team", split=k, kind=kind, compound=comp, A=A, B=B, folder=x["folder"], key=x["key"], dom=dom,
                     seq=None if dom == 0 else x["folder"].split("_", 1)[1], unstable=bool(x["unstable"]))
            r.update(chem(A, B, counts))
            dist = x["dist"]
            r.update(scores(x["pred"], z["pred"], x["y"], dist, x["mask"].bool(), float(x["e_pred"].sum()),
                            float(z["e_pred"].sum()), float(x["e_true"].sum())))
            if dom == 0 or kind.startswith("mixed"):
                dd = dist == 0
                r["def_disp"] = float(x["y"][dd].norm(dim=-1).max()) if dd.any() else np.nan
                r["def_pred"] = float((0.5 * (x["pred"] + z["pred"]))[dd].norm(dim=-1).max()) if dd.any() else np.nan
            rows.append(r)
    return rows


def new_rows(counts):
    rows = []
    for n, f in (("gen_antisite", "superset_point_gen_v1_test.pt"), ("gen_vac", "superset_point_gen_v1_vac_test.pt"),
                 ("gen_planar", "superset_planar_gen_v1_test.pt")):
        G = torch.load(os.path.join(DISP, "data", f), weights_only=False)
        P0, P1 = [torch.load(os.path.join(EV, f"{n}_{PRE}_s{s}_sp0.pt"), weights_only=False) for s in (0, 1)]
        for g, p0, p1 in zip(G, P0, P1):
            assert p0["folder"] == g.folder == p1["folder"]
            ids = p0["node_ids"]; assert torch.equal(torch.as_tensor(ids), torch.as_tensor(p1["node_ids"]))
            planar = g.domain == "planar"
            A, B = g.element_a, g.element_b
            dist = g.dist[ids]; y = g.disp[ids]
            mask = torch.ones(len(ids), dtype=torch.bool) if planar else dist <= 8.9 + 1e-6
            kind = "planar" if planar else point_kind(g.defect_key)
            r = dict(set="new", split=0, kind=kind, compound=f"{A}-{B}", A=A, B=B, folder=g.folder,
                     key=g.stack_sequence if planar else g.defect_key, dom=1 if planar else 0,
                     seq=g.stack_sequence if planar else None, unstable=bool(g.unstable))
            r.update(chem(A, B, counts))
            et = float((g.pe1 - g.pe0)[ids].sum())
            r.update(scores(p0["disp"], p1["disp"], y, dist, mask, float(p0["e_relax"]), float(p1["e_relax"]), et))
            r["dE_total"] = float(g.dE_total)
            if not planar:
                dd = dist == 0
                r["def_disp"] = float(y[dd].norm(dim=-1).max()) if dd.any() else np.nan
                r["def_pred"] = float((0.5 * (p0["disp"] + p1["disp"]))[dd].norm(dim=-1).max()) if dd.any() else np.nan
            rows.append(r)
    return rows


def element_counts():
    """Compounds per element in all data (team union + generated), any role."""
    import train_disp as T
    comps = set(T.union_keys())
    gen = os.path.join(DISP, "gen_data", "gen_v1", "SIMULATIONS")
    comps |= {json.load(open(os.path.join(gen, d, "gen.json")))["compound"] for d in os.listdir(gen)
              if os.path.isfile(os.path.join(gen, d, "gen.json"))}
    c = {}
    for k in comps:
        for el in set(k.split("-")):
            c[el] = c.get(el, 0) + 1
    return c, len(comps)


def main():
    counts, nc = element_counts()
    print(f"{nc} compounds in data", flush=True)
    rows = team_rows(counts); print(f"team rows {len(rows)}", flush=True)
    rows += new_rows(counts); print(f"all rows {len(rows)}", flush=True)
    for r in rows:
        r["offcentre"] = bool(r.get("def_disp", 0) > 0.02) if r["kind"].startswith("antisite") else False
    out = os.path.join(HERE, "table.pt")
    torch.save(dict(rows=rows, bins=BINS, counts=counts, model=PRE), out)
    from collections import Counter
    print(Counter((r["set"], r["kind"], r["unstable"]) for r in rows))
    print("->", out)


if __name__ == "__main__":
    main()
