"""Large relaxations: does a different position loss fix the drop-off above ~0.2 A?
Variants (production recipe on the full data, seed 0, union splits 0-2, paired by split):
  base    L1 per-atom loss (runs_full ..._vac_pl)
  wm1     L1, each structure weighted by clamp(max|d|/0.1 A, 1, 10)            (train_disp --w-mag 1)
  mse     squared loss                                                          (--loss mse)
  msewm1  squared loss + magnitude weighting

    bash displacement/failure/eval_large.sh   (GPU)
    python displacement/failure/compare_large.py -> failure/compare_large.{md,json}, plots/failure/F9_large_relaxations.{png,pdf}
    python displacement/failure/compare_large.py <variants.json> <name>   (later rounds: {"variants": {key: [runs dir, pattern]},
        "labels": {key: label}, "title": ...}; the first key is the reference; -> failure/<name>.{md,json}, plots/failure/<name>)

Three views, stable moving structures, binned by the true max |d| (point: within 8.9 A):
  team test     train_disp test items of the 3 splits (pooled for the bins; per split for the paired medians)
  new compounds the 119 held-out generated compounds (antisites, vacancies, planar), mean over the 3 split models
  own training  predictions on the split-0 model's own training compounds (does it FIT large relaxations?)
"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); sys.path.insert(0, DISP)
VAR = {"base": ("runs_full", "dfrecipe_genv1_vac_pl_s0"), "wm1": ("runs_large", "vac_pl_wm1_s0"),
       "mse": ("runs_large", "vac_pl_mse_s0"), "msewm1": ("runs_large", "vac_pl_msewm1_s0")}
LAB = {"base": "L1 (current)", "wm1": "L1 + magnitude weight", "mse": "MSE", "msewm1": "MSE + magnitude weight"}
COL = {"base": "#999999", "wm1": "#E69F00", "mse": "#56B4E9", "msewm1": "#009E73"}
EDGES = [0, 0.05, 0.1, 0.2, 0.5, 1.01]; BL = ["<0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5", "0.5-1"]
DOM = {0: "point", 1: "planar", 2: "mixed"}
OUT, FIG, TITLE = "compare_large", "F9_large_relaxations", "Large relaxations: loss variants"
if len(sys.argv) > 2:
    _c = json.load(open(sys.argv[1])); OUT = FIG = sys.argv[2]; TITLE = _c.get("title", OUT)
    VAR = {k: tuple(v) for k, v in _c["variants"].items()}; LAB = _c["labels"]
    _oi = ["#999999", "#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#0072B2", "#D55E00"]
    COL = {k: _oi[i % len(_oi)] for i, k in enumerate(VAR)}
REF = next(iter(VAR))


def ckpt(v, k):
    d, pat = VAR[v]
    f = glob.glob(os.path.join(DISP, d, "preds", f"*{pat}_sp{k}.pt"))
    assert len(f) == 1, (v, k, f)
    return f[0]


def row(dom, y, p, e_true=None, e_pred=None):
    yn = float(y.norm())
    return dict(dom=dom, d_max=float(y.norm(dim=-1).max()), r=float((p - y).norm() / yn), nr=float(p.norm() / yn),
                cos=float((p * y).sum() / max(float(p.norm()) * yn, 1e-12)),
                e_rel=abs(e_pred - e_true) / abs(e_true) if e_true is not None and abs(e_true) > 1e-3 else np.nan)


def team_test(v):
    out = {k: [] for k in range(3)}
    for k in range(3):
        for it in torch.load(ckpt(v, k), weights_only=False, map_location="cpu")["test"]:
            if it["unstable"] or it["null"]:
                continue
            m = it["mask"].bool()
            out[k].append(row(DOM[it["dom"]], it["y"][m], it["pred"][m], float(it["e_true"].sum()), float(it["e_pred"].sum())))
    return out


def from_superset(G, P, train_only=None):
    rows = []
    for g, p in zip(G, P):
        if g.unstable:
            continue
        if train_only is not None and not train_only(g):
            continue
        ids = p["node_ids"]; y = g.disp[ids]
        m = (g.dist[ids] <= 8.9 + 1e-6) if g.domain == "point" else torch.ones(len(ids), dtype=torch.bool)
        if float(y[m].norm(dim=-1).max()) < 1e-4:
            continue
        rows.append(row(g.domain, y[m], p["disp"][m], float((g.pe1 - g.pe0)[ids].sum()), float(p["e_relax"])))
    return rows


def new_compounds(v):
    out = {k: [] for k in range(3)}
    for n, f in (("gen_antisite", "superset_point_gen_v1_test.pt"), ("gen_vac", "superset_point_gen_v1_vac_test.pt"),
                 ("gen_planar", "superset_planar_gen_v1_test.pt")):
        G = torch.load(os.path.join(DISP, "data", f), weights_only=False)
        for k in range(3):
            key = os.path.basename(ckpt(v, k))[:-3]
            out[k] += from_superset(G, torch.load(os.path.join(HERE, "evallarge", f"{n}_{key}.pt"), weights_only=False))
    return out


def own_train(v):
    import train_disp as T
    keys = sorted(T.union_keys()); rng = np.random.default_rng(1000); rng.shuffle(keys)
    train = set(keys[:int(round(0.7 * len(keys)))])
    key = os.path.basename(ckpt(v, 0))[:-3]
    rows = []
    if not os.path.isfile(os.path.join(HERE, "trainfit", f"planar_{key}.pt")):
        return rows  # no train-fit predictions (eval_large.sh with NO_TRAINFIT=1)
    for n, f in (("planar", "superset_planar.pt"), ("mixed", "superset_mixed.pt"), ("point", "superset_point.pt"),
                 ("genplanar", "superset_planar_gen_v1_train.pt"), ("genpoint", "superset_point_gen_v1_train.pt")):
        G = torch.load(os.path.join(DISP, "data", f), weights_only=False)
        P = torch.load(os.path.join(HERE, "trainfit", f"{n}_{key}.pt"), weights_only=False)
        rows += from_superset(G, P, None if n.startswith("gen") else (lambda g: f"{g.element_a}-{g.element_b}" in train))
    return rows


def bins(rows, dom):
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = [r for r in rows if r["dom"] == dom and lo <= r["d_max"] < hi]
        out.append(dict(n=len(s), fail=float(np.mean([r["r"] > 0.3 for r in s])) if len(s) >= 5 else np.nan,
                        r=float(np.median([r["r"] for r in s])) if len(s) >= 5 else np.nan,
                        nr=float(np.median([r["nr"] for r in s])) if len(s) >= 5 else np.nan))
    return out


def main():
    res = {}
    for v in VAR:
        tt, nc = team_test(v), new_compounds(v)
        res[v] = dict(team=tt, new=nc, train=own_train(v))
        print("loaded", v, flush=True)
    L = [f"# {TITLE}", "",
         "Production recipe on the full data (team + generated antisites, vacancies, planar faults), seed 0, union splits 0–2. "
         "Stable moving structures; fail = r_disp > 0.3; bins by the true max |d|.", "",
         "## Paired medians (per split, mean over the 3 splits; in brackets: splits better than the first column)", "",
         "| set | metric | " + " | ".join(LAB[v] for v in VAR) + " |", "|---|---|" + "---|" * len(VAR)]
    summ = {}
    for s in ("team", "new"):
        for dom in ("point", "planar", "mixed"):
            for met, f in (("median r_disp", lambda x: np.median([r["r"] for r in x])),
                           ("median ΔE rel.", lambda x: np.nanmedian([r["e_rel"] for r in x])),
                           ("fail rate, max|d| ≥ 0.2 Å", lambda x: np.mean([r["r"] > 0.3 for r in x if r["d_max"] >= 0.2]) if any(r["d_max"] >= 0.2 for r in x) else np.nan)):
                vals = {}
                for v in VAR:
                    vals[v] = np.array([f([r for r in res[v][s][k] if r["dom"] == dom]) if any(r["dom"] == dom for r in res[v][s][k]) else np.nan for k in range(3)])
                if np.all(np.isnan(vals[REF])):
                    continue
                pct = "ΔE" in met or "fail" in met
                fm = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.3f}")
                cells = []
                for v in VAR:
                    better = int(np.sum(vals[v] < vals[REF])) if v != REF else None
                    cells.append(fm(np.nanmean(vals[v])) + ("" if better is None else f" ({better}/3)"))
                L.append(f"| {'team test' if s == 'team' else 'new compounds'} {dom} | {met} | " + " | ".join(cells) + " |")
                summ[f"{s}|{dom}|{met}"] = {v: vals[v].tolist() for v in VAR}
    L += ["", "## Failure rate by relaxation size (pooled over the 3 splits)", ""]
    for s, name in (("train", "own training compounds (split 0)"), ("team", "team test compounds"), ("new", "new compounds (119 held out)")):
        L += [f"### {name}", "", "| domain | variant | " + " | ".join(BL) + " |", "|---|---|" + "---|" * len(BL)]
        for dom in ("point", "planar", "mixed"):
            for v in VAR:
                rows = res[v][s] if s == "train" else [r for k in range(3) for r in res[v][s][k]]
                b = bins(rows, dom)
                if all(np.isnan(x["fail"]) for x in b):
                    continue
                L.append(f"| {dom} | {LAB[v]} | " + " | ".join("–" if np.isnan(x["fail"]) else f"{100 * x['fail']:.0f}% ({x['nr']:.2f}×, n {x['n']})" for x in b) + " |")
        L.append("")
    L.append("Cells: failure rate (median |pred|/|true|, n).")
    open(os.path.join(HERE, f"{OUT}.md"), "w").write("\n".join(L) + "\n")
    json.dump(summ, open(os.path.join(HERE, f"{OUT}.json"), "w"), indent=1)
    print("\n".join(L))
    if len(VAR) <= 7:  # too many bars otherwise (feature study: feat_importance.py plots instead)
        plot(res)


def plot(res):
    os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 3, figsize=(14, 10), sharey=True)
    for i, (s, name) in enumerate((("train", "own training compounds"), ("team", "team test compounds"), ("new", "new compounds"))):
        for j, dom in enumerate(("point", "planar", "mixed")):
            ax = axs[i, j]; w = 0.8 / len(VAR)
            for q, v in enumerate(VAR):
                rows = res[v][s] if s == "train" else [r for k in range(3) for r in res[v][s][k]]
                b = bins(rows, dom)
                ax.bar(np.arange(len(BL)) + (q - (len(VAR) - 1) / 2) * w, [x["fail"] for x in b], w * 0.92, color=COL[v], label=LAB[v])
            ax.set_xticks(np.arange(len(BL))); ax.set_xticklabels(BL, fontsize=8); ax.set_ylim(0, 1.05)
            ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3)
            ax.set_title(f"{name}: {dom}", fontsize=9.5)
            if j == 0:
                ax.set_ylabel("fraction failing (r_disp > 0.3)")
            if i == 2:
                ax.set_xlabel("true max |d| (A)")
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=min(len(VAR), 4), frameon=False)
    fig.suptitle(f"{TITLE}: failure rate by relaxation size (stable cells)", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DISP, "plots", "failure", f"{FIG}.{ext}"), dpi=200)
    print("saved", FIG)


if __name__ == "__main__":
    main()
