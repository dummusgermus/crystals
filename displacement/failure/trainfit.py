"""Large relaxations: does the model under-predict them already on its OWN training compounds (fit / loss problem)
or only on unseen compounds (generalisation)? One model (runs_full vac_pl, seed 0, split 0), predictions of
failure/trainfit/*.pt (predict_disp on the full supersets), compounds labelled train / val / test by union split 0
(generated training compounds = train).
    python displacement/failure/trainfit.py
"""
import glob, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); sys.path.insert(0, DISP)
import train_disp as T
keys = sorted(T.union_keys()); rng = np.random.default_rng(1000); rng.shuffle(keys)
n1 = int(round(0.7 * len(keys))); n2 = n1 + int(round(0.15 * len(keys)))
PART = {k: ("train" if i < n1 else "val" if i < n2 else "test") for i, k in enumerate(keys)}
SUP = dict(planar="superset_planar.pt", mixed="superset_mixed.pt", point="superset_point.pt",
           genplanar="superset_planar_gen_v1_train.pt", genpoint="superset_point_gen_v1_train.pt")
rows = []
for n, f in SUP.items():
    G = torch.load(os.path.join(DISP, "data", f), weights_only=False)
    P = torch.load(glob.glob(os.path.join(HERE, "trainfit", f"{n}_*.pt"))[0], weights_only=False)
    for g, p in zip(G, P):
        if g.unstable:
            continue
        ids = p["node_ids"]; y = g.disp[ids]; d = p["disp"]
        m = (g.dist[ids] <= 8.9 + 1e-6) if g.domain == "point" else torch.ones(len(ids), dtype=torch.bool)
        y, d = y[m], d[m]
        if float(y.norm(dim=-1).max()) < 1e-4:
            continue
        comp = f"{g.element_a}-{g.element_b}"
        part = "train" if n.startswith("gen") else PART.get(comp, "?")
        rows.append(dict(dom=g.domain, part=part, d_max=float(y.norm(dim=-1).max()), r=float((d - y).norm() / y.norm()),
                         nr=float(d.norm() / y.norm()), pmax=float(d.norm(dim=-1).max())))
edges = [0, 0.05, 0.1, 0.2, 0.5, 1.01]; labs = ["<0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5", "0.5-1"]
print("cells: fail rate (r>0.3) | median |pred|/|true| | n")
for dom in ("point", "planar", "mixed"):
    for part in ("train", "test"):
        x = [r for r in rows if r["dom"] == dom and r["part"] == part]
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = [r for r in x if lo <= r["d_max"] < hi]
            out.append(f"{np.mean([r['r'] > 0.3 for r in s]):.2f}|{np.median([r['nr'] for r in s]):.2f}|{len(s)}" if len(s) >= 5 else "-")
        print(f"{dom:7s} {part:5s}", "  ".join(f"{l}: {o}" for l, o in zip(labs, out)))
torch.save(rows, os.path.join(HERE, "trainfit_rows.pt"))
