"""Failure analysis, stage 2: figures + report from failure/table.pt (collect.py).

    python displacement/failure/analyze.py  -> displacement/plots/failure/F*.{png,pdf}, displacement/failure/REPORT.md

A structure "fails" when r_disp > 0.3 (the prediction removes less than ~70 % of the displacement error of predicting
no motion). Each structure gets ONE outcome, first matching rule wins:
  unstable cell        the builder flagged it (point: far field moves > 0.05 A; planar: max |d| > 1 A or c changes > 10 %)
  ok                   r_disp <= 0.3
  off-centre antisite  the antisite atom itself moves > 0.02 A (symmetry broken: the direction is arbitrary)
  large relaxation     max |d| >= 0.2 A (stable flag, but far beyond the typical 0.05-0.1 A)
  unstable compound    another cell of the same compound is unstable (the C15 host is close to instability)
  f-element A site     U, Np, Pu, Ce, Th on the A site
  tiny relaxation      max |d| < 0.05 A (relative error inflated by a small denominator; absolute error small)
  other
"""
import collections
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); CODE = os.path.dirname(DISP)
OUT = os.path.join(DISP, "plots", "failure"); os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

FAIL = 0.3
F_EL = {"U", "Np", "Pu", "Ce", "Th"}
# Okabe-Ito
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", verm="#D55E00",
          purple="#CC79A7", black="#000000", grey="#999999")
CAUSES = ["ok", "unstable cell", "off-centre antisite", "large relaxation", "unstable compound", "f-element A site",
          "tiny relaxation", "other"]
CCOL = {"ok": "#D9D9D9", "unstable cell": OI["verm"], "off-centre antisite": OI["purple"], "large relaxation": OI["orange"],
        "unstable compound": OI["yellow"], "f-element A site": OI["blue"], "tiny relaxation": OI["sky"], "other": OI["grey"]}
DOMCOL = {"point": OI["blue"], "planar": OI["orange"], "mixed": OI["green"]}
E = json.load(open(os.path.join(CODE, "element_properties.json")))["elements"]
L = []  # report lines


def dom_name(r):
    return "point" if r["dom"] == 0 else ("planar" if r["dom"] == 1 else "mixed")


def group(r):
    k = r["kind"]
    if k.startswith("antisite"):
        return "antisites"
    if k.startswith("vacancy"):
        return "vacancies"
    return {"planar": "planar", "pristine": "pristine"}.get(k, "mixed")


def auc(y, v):
    y = np.asarray(y, bool); v = np.asarray(v, float); rk = rankdata(v); n1 = y.sum(); n0 = len(y) - n1
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.25, lw=0.6)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig); print("saved", name, flush=True)


def load():
    T = torch.load(os.path.join(HERE, "table.pt"), weights_only=False)
    R = [r for r in T["rows"] if not r["null"]]
    unst = collections.Counter(r["compound"] for r in R if r["unstable"])
    ncomp = collections.Counter(r["compound"] for r in R)
    for r in R:
        r["err_norm"] = r["r"] * r["d_norm"]
        r["fail"] = r["unstable"] or r["r"] > FAIL
        r["unst_frac"] = unst[r["compound"]] / ncomp[r["compound"]]
        if r["unstable"]:
            c = "unstable cell"
        elif r["r"] <= FAIL:
            c = "ok"
        elif r["kind"].startswith("antisite") and r["offcentre"]:
            c = "off-centre antisite"
        elif r["d_max"] >= 0.2:
            c = "large relaxation"
        elif unst[r["compound"]] > 0:
            c = "unstable compound"
        elif r["A"] in F_EL:
            c = "f-element A site"
        elif r["d_max"] < 0.05:
            c = "tiny relaxation"
        else:
            c = "other"
        r["cause"] = c
    pristine = [r for r in T["rows"] if r["kind"] == "pristine"]
    return R, T, pristine


# ----------------------------------------------------------------------------- F1 overview
def f1_overview(R):
    cats = [(s, g) for s in ("team", "new") for g in ("antisites", "vacancies", "planar", "mixed")]
    cats = [c for c in cats if any(r["set"] == c[0] and group(r) == c[1] for r in R)]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    L.append("## 1. Overview: how often and why the model fails (F1)\n")
    L.append("All held-out structures, including cells the builder flags as unstable. Fail = r_disp > 0.3.\n")
    L.append("| set | type | n | ok | " + " | ".join(CAUSES[1:]) + " |")
    L.append("|---|---|---|---|" + "---|" * (len(CAUSES) - 1))
    left = np.zeros(len(cats))
    fr = {c: [] for c in CAUSES}
    for s, g in cats:
        x = [r for r in R if r["set"] == s and group(r) == g]
        cnt = collections.Counter(r["cause"] for r in x)
        for c in CAUSES:
            fr[c].append(cnt[c] / len(x))
        L.append(f"| {s} | {g} | {len(x)} | " + " | ".join(f"{100 * cnt[c] / len(x):.0f}%" for c in CAUSES) + " |")
    y = np.arange(len(cats))[::-1]
    for c in CAUSES:
        v = np.array(fr[c])
        ax.barh(y, v, left=left, color=CCOL[c], label=c, edgecolor="white", linewidth=1.2, height=0.72)
        for yi, li, vi in zip(y, left, v):
            if vi >= 0.06:
                ax.text(li + vi / 2, yi, f"{100 * vi:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="white" if c in ("unstable cell", "f-element A site", "off-centre antisite") else "black")
        left += v
    ax.set_yticks(y); ax.set_yticklabels([f"{'team' if s == 'team' else 'new'} {g}" for s, g in cats])
    ax.set_xlim(0, 1); ax.set_xlabel("fraction of held-out structures")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Outcome of every held-out structure (first matching cause; fail = r_disp > 0.3)", fontsize=10)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.09))
    save(fig, "F1_overview")
    L.append("")


# ----------------------------------------------------------------------------- F2 relaxation size
def f2_magnitude(R):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
    ax = axs[0]
    for d in ("point", "planar", "mixed"):
        x = [r for r in R if dom_name(r) == d]
        st = [r for r in x if not r["unstable"]]; un = [r for r in x if r["unstable"]]
        ax.scatter([r["d_max"] for r in st], [r["pred_max"] for r in st], s=6, alpha=0.35, color=DOMCOL[d], lw=0, label=f"{d}")
        ax.scatter([r["d_max"] for r in un], [r["pred_max"] for r in un], s=14, alpha=0.8, color=DOMCOL[d], marker="x", lw=0.8)
    lim = (3e-3, 8)
    ax.plot(lim, lim, color="k", lw=0.8); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.axvline(1.0, color=OI["verm"], lw=0.8, ls="--")
    ax.set_xlabel("true max |d| (A)"); ax.set_ylabel("predicted max |d| (A)")
    ax.set_title("a) largest displacement: true vs predicted\n(dots stable, crosses unstable cells)", fontsize=9.5); style(ax)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    # failure rate vs d_max
    ax = axs[1]
    edges = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 100])
    labs = ["<0.02", "0.02-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5", "0.5-1", ">1"]
    w = 0.27
    L.append("## 2. Relaxation size (F2)\n")
    L.append("| true max \\|d\\| (A) | " + " | ".join(labs) + " |"); L.append("|---|" + "---|" * len(labs))
    for j, d in enumerate(("point", "planar", "mixed")):
        x = [r for r in R if dom_name(r) == d]
        dm = np.array([r["d_max"] for r in x]); f = np.array([r["fail"] for r in x])
        rates, ns = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (dm >= lo) & (dm < hi); ns.append(int(m.sum())); rates.append(f[m].mean() if m.sum() >= 5 else np.nan)
        ax.bar(np.arange(len(labs)) + (j - 1) * w, rates, w * 0.92, color=DOMCOL[d], label=d)
        L.append(f"| {d}: fail rate (n) | " + " | ".join("–" if np.isnan(v) else f"{100 * v:.0f}% ({n})" for v, n in zip(rates, ns)) + " |")
    ax.set_xticks(np.arange(len(labs))); ax.set_xticklabels(labs, fontsize=8); ax.set_xlabel("true max |d| (A)")
    ax.set_ylabel("fraction failing (incl. unstable)"); ax.set_ylim(0, 1.05); style(ax)
    ax.set_title("b) failure rate vs size of the relaxation", fontsize=9.5); ax.legend(fontsize=8, frameon=False)
    # magnitude ratio vs d_max (stable, moving)
    ax = axs[2]
    for d in ("point", "planar", "mixed"):
        x = [r for r in R if dom_name(r) == d and not r["unstable"]]
        dm = np.array([r["d_max"] for r in x]); nr = np.array([r["norm_ratio"] for r in x])
        cen, med, q1, q3 = [], [], [], []
        for lo, hi in zip(edges[:-2], edges[1:-1]):
            m = (dm >= lo) & (dm < hi)
            if m.sum() >= 8:
                cen.append(np.sqrt(max(lo, 0.01) * hi)); med.append(np.median(nr[m])); q1.append(np.percentile(nr[m], 25)); q3.append(np.percentile(nr[m], 75))
        ax.plot(cen, med, "-o", color=DOMCOL[d], ms=4, lw=2, label=d)
        ax.fill_between(cen, q1, q3, color=DOMCOL[d], alpha=0.15, lw=0)
    ax.axhline(1, color="k", lw=0.8); ax.set_xscale("log"); ax.set_ylim(0, 2)
    ax.set_xlabel("true max |d| (A), stable cells"); ax.set_ylabel("|predicted field| / |true field|")
    ax.set_title("c) predicted / true magnitude (median, IQR)\n< 1: the model under-predicts", fontsize=9.5); style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); save(fig, "F2_relaxation_size")
    st = [r for r in R if not r["unstable"]]
    big = [r for r in st if r["d_max"] >= 0.2]
    L.append(f"\nStable cells with max |d| >= 0.2 A: {len(big)}, median |pred|/|true| {np.median([r['norm_ratio'] for r in big]):.2f}; "
             f"below 0.2 A: {np.median([r['norm_ratio'] for r in st if r['d_max'] < 0.2]):.2f}.")
    un = [r for r in R if r["unstable"]]
    L.append(f"Unstable cells: {len(un)}, median true max |d| {np.median([r['d_max'] for r in un]):.2f} A, predicted "
             f"{np.median([r['pred_max'] for r in un]):.2f} A, median |pred|/|true| {np.median([r['norm_ratio'] for r in un]):.2f}.\n")


# ----------------------------------------------------------------------------- F3 instability / compound
def f3_compound(R):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
    st = [r for r in R if not r["unstable"]]
    ax = axs[0]
    bins = np.logspace(-2.3, 0.7, 40)
    L.append("## 3. Compounds close to instability (F3)\n")
    for lab, col, sel in (("no unstable cell in compound", OI["sky"], lambda r: r["unst_frac"] == 0),
                          ("compound has unstable cells", OI["verm"], lambda r: r["unst_frac"] > 0)):
        v = [r["r"] for r in st if sel(r)]
        ax.hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.45, color=col, label=f"{lab} (n={len(v)})")
        L.append(f"- stable cells, {lab}: n {len(v)}, median r_disp {np.median(v):.3f}, failing {100 * np.mean(np.array(v) > FAIL):.0f}%")
    ax.axvline(FAIL, color="k", lw=0.8, ls="--"); ax.set_xscale("log"); ax.set_xlabel("r_disp (stable cells)"); ax.set_ylabel("density")
    ax.set_title("a) stable cells of compounds with / without\nunstable siblings", fontsize=9.5); style(ax); ax.legend(fontsize=7.5, frameon=False)
    # compound-level: fail rate of stable cells vs unstable fraction
    ax = axs[1]
    by = collections.defaultdict(list)
    for r in R:
        by[(r["set"], r["compound"])].append(r)
    xs, ys, ss, cs = [], [], [], []
    for (s, c), v in by.items():
        sv = [r for r in v if not r["unstable"]]
        if len(sv) < 4:
            continue
        xs.append(v[0]["unst_frac"]); ys.append(np.mean([r["r"] > FAIL for r in sv])); ss.append(len(sv)); cs.append(OI["blue"] if s == "team" else OI["orange"])
    jit = np.random.default_rng(0).uniform(-0.012, 0.012, len(xs))
    ax.scatter(np.array(xs) + jit, ys, s=np.array(ss) * 1.5, c=cs, alpha=0.55, lw=0)
    ax.scatter([], [], c=OI["blue"], label="team compound"); ax.scatter([], [], c=OI["orange"], label="new compound")
    ax.set_xlabel("fraction of the compound's cells that are unstable"); ax.set_ylabel("fraction of its stable cells failing")
    ax.set_title("b) per compound (marker size = # stable cells)", fontsize=9.5); style(ax); ax.legend(fontsize=8, frameon=False)
    # variance of log r explained by compound
    ax = axs[2]
    L.append("")
    names, vals = [], []
    for s in ("team", "new"):
        for d in ("point", "planar", "mixed"):
            x = [r for r in st if r["set"] == s and dom_name(r) == d]
            if len(x) < 30:
                continue
            lr = np.log([r["r"] for r in x]); c = [r["compound"] for r in x]
            m = {k: np.mean([l_ for l_, cc in zip(lr, c) if cc == k]) for k in set(c)}
            ev = 1 - np.var(lr - np.array([m[k] for k in c])) / np.var(lr)
            names.append(f"{s}\n{d}"); vals.append(ev)
            L.append(f"- {s} {d}: compound identity explains {100 * ev:.0f}% of the variance of log r_disp (stable cells)")
    ax.bar(names, vals, color=[OI["blue"] if n.startswith("team") else OI["orange"] for n in names], width=0.6)
    ax.set_ylim(0, 1); ax.set_ylabel("share of variance of log r_disp"); style(ax)
    ax.set_title("c) how much of the error is 'which compound'", fontsize=9.5)
    fig.tight_layout(); save(fig, "F3_compounds")
    L.append("")


# ----------------------------------------------------------------------------- F4 chemistry map
def f4_chemistry(R):
    by = collections.defaultdict(list)
    for r in R:
        by[r["compound"]].append(r)
    As = sorted({r["A"] for r in R}, key=lambda e: E.get(e, {}).get("mendeleev_no", 999))
    Bs = sorted({r["B"] for r in R}, key=lambda e: E.get(e, {}).get("mendeleev_no", 999))
    M1 = np.full((len(As), len(Bs)), np.nan); M2 = np.full_like(M1, np.nan); NEW = np.zeros_like(M1, bool)
    for c, v in by.items():
        i, j = As.index(v[0]["A"]), Bs.index(v[0]["B"])
        sv = [r for r in v if not r["unstable"]]
        M1[i, j] = np.mean([r["fail"] for r in v]); M2[i, j] = np.mean([r["unstable"] for r in v]); NEW[i, j] = v[0]["set"] == "new"
    fig, axs = plt.subplots(1, 2, figsize=(15, 9.5))
    cmap = plt.get_cmap("magma_r").copy(); cmap.set_bad("white")
    for ax, M, t in ((axs[0], M1, "a) fraction of cells failing (incl. unstable)"), (axs[1], M2, "b) fraction of cells unstable (builder flag)")):
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(Bs))); ax.set_xticklabels(Bs, fontsize=7.5); ax.set_yticks(range(len(As))); ax.set_yticklabels(As, fontsize=7.5)
        ax.set_xlabel("B element (16d site), Pettifor order"); ax.set_ylabel("A element (8a site), Pettifor order")
        ii, jj = np.nonzero(NEW)
        ax.scatter(jj, ii, s=4, c="#00C0FF", marker="o", lw=0)
        ax.set_title(t, fontsize=10)
        ax.set_xticks(np.arange(-0.5, len(Bs)), minor=True); ax.set_yticks(np.arange(-0.5, len(As)), minor=True)
        ax.grid(which="minor", color="#EEEEEE", lw=0.4); ax.tick_params(which="minor", length=0)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.suptitle("Where in chemistry the model fails: held-out compounds (team: test splits; new: 119 held-out). "
                 "Blue dot = generated compound; white = not held out / no data", fontsize=10)
    fig.tight_layout(); save(fig, "F4_chemistry_map")
    ok = ~np.isnan(M1)
    L.append("## 4. Chemistry map (F4)\n")
    L.append(f"- {ok.sum()} held-out compounds. Correlation between a compound's failure fraction and its unstable fraction: "
             f"{np.corrcoef(M1[ok], M2[ok])[0, 1]:.2f}.")
    # element marginals
    el = collections.defaultdict(list)
    for r in R:
        el[("A", r["A"])].append(r["fail"]); el[("B", r["B"])].append(r["fail"])
    rows = sorted([(np.mean(v), k, len(v)) for k, v in el.items() if len(v) >= 20], reverse=True)
    L.append("- Worst elements (failure fraction of all their cells, >= 20 cells): " +
             ", ".join(f"{k[1]} ({k[0]}) {100 * m:.0f}% of {n}" for m, k, n in rows[:10]))
    L.append("- Best: " + ", ".join(f"{k[1]} ({k[0]}) {100 * m:.0f}% of {n}" for m, k, n in rows[-8:]))
    st = [r for r in R if not r["unstable"]]
    from scipy.stats import spearmanr
    L.append("- Simple descriptors barely predict the error of stable cells (Spearman with r_disp): " + ", ".join(
        f"{n} {spearmanr([r[f] for r in st if not np.isnan(r[f])], [r['r'] for r in st if not np.isnan(r[f])])[0]:+.2f}"
        for f, n in (("r_ratio", "radius ratio A/B"), ("d_en", "electronegativity difference"), ("n_a", "# compounds with A"), ("n_b", "# compounds with B"))))
    L.append("")


# ----------------------------------------------------------------------------- F5 planar
def f5_planar(R, T):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axs[0]
    pl = [r for r in R if r["dom"] == 1]
    seqs = sorted({r["seq"] for r in pl}, key=lambda s: (len(s), s))
    w = 0.38
    L.append("## 5. Planar faults (F5)\n")
    L.append("| sequence | team: fail % | team: median r (stable) | new: fail % | new: median r (stable) | new: unstable % |")
    L.append("|---|---|---|---|---|---|")
    for j, s in enumerate(("team", "new")):
        vals = [np.mean([r["fail"] for r in pl if r["set"] == s and r["seq"] == q]) for q in seqs]
        ax.bar(np.arange(len(seqs)) + (j - 0.5) * w, vals, w * 0.92, color=OI["blue"] if s == "team" else OI["orange"], label=f"{s} compounds")
    for q in seqs:
        t = [r for r in pl if r["set"] == "team" and r["seq"] == q]; n = [r for r in pl if r["set"] == "new" and r["seq"] == q]
        L.append(f"| {q} | {100 * np.mean([r['fail'] for r in t]):.0f}% | {np.median([r['r'] for r in t if not r['unstable']]):.3f} | "
                 f"{100 * np.mean([r['fail'] for r in n]):.0f}% | {np.median([r['r'] for r in n if not r['unstable']]):.3f} | "
                 f"{100 * np.mean([r['unstable'] for r in n]):.0f}% |")
    ax.set_xticks(np.arange(len(seqs))); ax.set_xticklabels(seqs, rotation=40, ha="right", fontsize=7.5)
    ax.set_ylabel("fraction failing (incl. unstable)"); style(ax); ax.legend(fontsize=8, frameon=False)
    ax.set_title("a) planar faults by stacking sequence (short to long)", fontsize=9.5)
    # error vs distance profiles: ok vs failing stable planar & point
    ax = axs[1]
    bins = T["bins"]; cen = bins + 0.5
    for d, ls in (("point", "-"), ("planar", "--")):
        for lab, sel, col in (("ok", lambda r: r["r"] <= FAIL, OI["green"]), ("failing", lambda r: r["r"] > FAIL, OI["verm"])):
            x = [r for r in R if dom_name(r) == d and not r["unstable"] and sel(r)]
            e2 = np.sum([r["prof_err2"] for r in x], 0); s2 = np.sum([r["prof_sig2"] for r in x], 0); n = np.sum([r["prof_n"] for r in x], 0)
            m = n > 50
            ax.plot(cen[m], np.sqrt(e2[m] / n[m]), ls, color=col, lw=2, label=f"{d}, {lab}: RMS error")
            ax.plot(cen[m], np.sqrt(s2[m] / n[m]), ls, color=col, lw=0.9, alpha=0.6)
    ax.set_yscale("log"); ax.set_xlabel("distance from the defect / nearest fault atom (A)"); ax.set_ylabel("per-atom RMS (A)")
    ax.set_title("b) where in the cell the error sits (thick: error, thin: true |d|)", fontsize=9.5); style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout(); save(fig, "F5_planar_and_profile")
    L.append("")


# ----------------------------------------------------------------------------- F6 energy
def f6_energy(R):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    L.append("## 6. Energy (F6)\n")
    ax = axs[0]
    for d in ("point", "planar", "mixed"):
        x = [r for r in R if dom_name(r) == d and not np.isnan(r.get("e_rel", np.nan))]
        st = [r for r in x if not r["unstable"]]; un = [r for r in x if r["unstable"]]
        ax.scatter([-r["e_true"] for r in st], [-r["e_pred"] for r in st], s=6, alpha=0.35, color=DOMCOL[d], lw=0, label=d)
        ax.scatter([-r["e_true"] for r in un], [-r["e_pred"] for r in un], s=14, alpha=0.8, color=DOMCOL[d], marker="x", lw=0.8)
    lim = (1e-3, 60); ax.plot(lim, lim, "k", lw=0.8); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("true relaxation energy −ΔE (eV)"); ax.set_ylabel("predicted −ΔE (eV)"); style(ax)
    ax.set_title("a) relaxation energy (dots stable, crosses unstable)", fontsize=9.5); ax.legend(fontsize=8, frameon=False)
    ax = axs[1]
    edges = [1e-3, 0.03, 0.1, 0.3, 1, 3, 100]
    labs = ["<0.03", "0.03-0.1", "0.1-0.3", "0.3-1", "1-3", ">3"]
    w = 0.27
    L.append("| −ΔE (eV) | " + " | ".join(labs) + " |"); L.append("|---|" + "---|" * len(labs))
    for j, d in enumerate(("point", "planar", "mixed")):
        x = [r for r in R if dom_name(r) == d and not np.isnan(r.get("e_rel", np.nan)) and not r["unstable"]]
        et = -np.array([r["e_true"] for r in x]); sg = np.array([(r["e_pred"] - r["e_true"]) / r["e_true"] for r in x])  # >0: |pred| too large if same sign
        med = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (et >= lo) & (et < hi); med.append(np.median(sg[m]) if m.sum() >= 8 else np.nan)
        ax.bar(np.arange(len(labs)) + (j - 1) * w, med, w * 0.92, color=DOMCOL[d], label=d)
        L.append(f"| {d}: median signed rel. error (stable) | " + " | ".join("–" if np.isnan(v) else f"{100 * v:+.0f}%" for v in med) + " |")
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(np.arange(len(labs))); ax.set_xticklabels(labs)
    ax.set_xlabel("true −ΔE (eV), stable cells"); ax.set_ylabel("median (E_pred − E_true) / E_true"); style(ax)
    ax.set_title("b) signed energy error: < 0 = relaxation energy under-predicted", fontsize=9.5); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); save(fig, "F6_energy")
    un = [r for r in R if r["unstable"] and not np.isnan(r.get("e_rel", np.nan))]
    L.append(f"\nUnstable cells: median −ΔE true {np.median([-r['e_true'] for r in un]):.2f} eV, predicted "
             f"{np.median([-r['e_pred'] for r in un]):.2f} eV (median rel. error {100 * np.median([r['e_rel'] for r in un]):.0f}%).\n")


# ----------------------------------------------------------------------------- F7 detectability
def f7_detect(R):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
    L.append("## 7. Can we see failures coming? Seed disagreement (F7)\n")
    L.append("u = ||d_seed0 − d_seed1|| over the scored atoms (A), from the two ensemble members; no label needed.\n")
    ax = axs[0]
    for d in ("point", "planar", "mixed"):
        x = [r for r in R if dom_name(r) == d]
        ax.scatter([r["u_disp"] for r in x], [min(r["r"], 3) for r in x], s=5, alpha=0.35, color=DOMCOL[d], lw=0, label=d)
    ax.axhline(FAIL, color="k", lw=0.8, ls="--"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("seed disagreement u (A)"); ax.set_ylabel("r_disp (clipped at 3)"); style(ax); ax.legend(fontsize=8, frameon=False)
    ax.set_title("a) disagreement vs actual error", fontsize=9.5)
    ax = axs[1]
    for lab, sel, col in (("all structures", lambda r: True, OI["black"]), ("point", lambda r: r["dom"] == 0, DOMCOL["point"]),
                          ("planar", lambda r: r["dom"] == 1, DOMCOL["planar"]), ("mixed", lambda r: r["dom"] == 2, DOMCOL["mixed"])):
        x = [r for r in R if sel(r)]
        y = np.array([r["fail"] for r in x]); v = np.array([r["u_disp"] for r in x])
        o = np.argsort(-v); tp = np.cumsum(y[o]) / y.sum(); fp = np.cumsum(~y[o]) / (~y).sum()
        a = auc(y, v)
        ax.plot(np.r_[0, fp], np.r_[0, tp], color=col, lw=1.8, label=f"{lab}: AUC {a:.2f}")
        L.append(f"- {lab}: AUC for flagging failures (incl. unstable) {a:.2f}; unstable cells alone {auc([r['unstable'] for r in x], [r['u_disp'] for r in x]):.2f}"
                 if any(r["unstable"] for r in x) else f"- {lab}: AUC {a:.2f}")
    ax.plot([0, 1], [0, 1], color=OI["grey"], lw=0.8, ls=":")
    ax.set_xlabel("false-alarm rate (good structures flagged)"); ax.set_ylabel("share of failures caught"); style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right"); ax.set_title("b) ROC: flag by disagreement", fontsize=9.5)
    # coverage: keep the most confident x%, what is the failure rate of the kept ones
    ax = axs[2]
    L.append("\n| flag the most uncertain | failures caught | failure rate of the rest | median r_disp of the rest |")
    L.append("|---|---|---|---|")
    for s, col in (("team", OI["blue"]), ("new", OI["orange"])):
        x = [r for r in R if r["set"] == s]
        v = np.array([r["u_disp"] for r in x]); y = np.array([r["fail"] for r in x]); rr = np.array([r["r"] for r in x])
        o = np.argsort(v)  # most confident first
        frac = np.linspace(0.05, 1, 40); kept_fail = [y[o[:max(1, int(f * len(o)))]].mean() for f in frac]
        ax.plot(1 - frac, kept_fail, color=col, lw=2, label=f"{s} compounds")
        for q in (0.1, 0.2, 0.3):
            k = o[:int((1 - q) * len(o))]; fl = o[int((1 - q) * len(o)):]
            L.append(f"| {s}: top {int(100 * q)}% | {100 * y[fl].sum() / y.sum():.0f}% | {100 * y[k].mean():.1f}% (all: {100 * y.mean():.1f}%) | {np.median(rr[k]):.3f} |")
    ax.set_xlabel("share of structures flagged (most uncertain first)"); ax.set_ylabel("failure rate of the unflagged rest"); style(ax)
    ax.legend(fontsize=8, frameon=False); ax.set_title("c) flag the most uncertain, trust the rest", fontsize=9.5)
    fig.tight_layout(); save(fig, "F7_detectability")
    L.append("")


# ----------------------------------------------------------------------------- F8 gallery
_cache = {}


def atoms_of(r, model):
    """Per-atom (dist, true d, pred d) of one row, from the saved predictions."""
    if r["set"] == "team":
        out = []
        for s in (0, 1):
            f = os.path.join(DISP, "runs_full", "preds", f"{model}_s{s}_sp{r['split']}.pt")
            if f not in _cache:
                _cache[f] = torch.load(f, weights_only=False, map_location="cpu")["test"]
            out.append(next(x for x in _cache[f] if (x["folder"], x["key"], x["dom"]) == (r["folder"], r["key"], r["dom"])))
        m = out[0]["mask"].bool()
        return out[0]["dist"][m], out[0]["y"][m], (0.5 * (out[0]["pred"] + out[1]["pred"]))[m]
    n, f = (("gen_planar", "superset_planar_gen_v1_test.pt") if r["dom"] == 1 else
            ("gen_vac", "superset_point_gen_v1_vac_test.pt") if r["kind"].startswith("vacancy") else ("gen_antisite", "superset_point_gen_v1_test.pt"))
    if f not in _cache:
        _cache[f] = torch.load(os.path.join(DISP, "data", f), weights_only=False)
    G = _cache[f]
    P = []
    for s in (0, 1):
        pf = os.path.join(DISP, "gen_data", "evalfull", f"{n}_{model}_s{s}_sp0.pt")
        if pf not in _cache:
            _cache[pf] = torch.load(pf, weights_only=False)
        P.append(_cache[pf])
    i = next(i for i, g in enumerate(G) if g.folder == r["folder"] and (g.stack_sequence if r["dom"] == 1 else g.defect_key) == r["key"])
    g = G[i]; ids = P[0][i]["node_ids"]; dist = g.dist[ids]
    m = torch.ones(len(ids), dtype=torch.bool) if r["dom"] == 1 else dist <= 8.9 + 1e-6
    return dist[m], g.disp[ids][m], (0.5 * (P[0][i]["disp"] + P[1][i]["disp"]))[m]


def f8_gallery(R, model):
    picks = []
    rng = np.random.default_rng(1)
    for c in ("ok", "unstable cell", "off-centre antisite", "large relaxation", "unstable compound", "tiny relaxation"):
        x = sorted([r for r in R if r["cause"] == c], key=lambda r: r["r"])
        if x:
            picks.append((c, x[len(x) // 2]))  # median case of that class
    fig, axs = plt.subplots(2, 3, figsize=(14, 8)); axs = axs.ravel()
    for ax, (c, r) in zip(axs, picks):
        d, y, p = atoms_of(r, model)
        ax.scatter(d, y.norm(dim=-1), s=10, color=OI["black"], alpha=0.6, lw=0, label="true |d|")
        ax.scatter(d, p.norm(dim=-1), s=10, color=OI["blue"], alpha=0.7, lw=0, label="predicted |d|")
        ax.scatter(d, (p - y).norm(dim=-1), s=6, color=OI["verm"], marker="x", lw=0.6, alpha=0.7, label="|error|")
        ax.set_yscale("symlog", linthresh=1e-3); style(ax)
        ax.set_xlabel("distance from defect / fault (A)"); ax.set_ylabel("A")
        ax.set_title(f"{c}: {r['set']} {r['compound']} {r['kind']} {r['seq'] or ''}\n"
                     f"r {r['r']:.2f}, cos {r['cos']:.2f}, |pred|/|true| {r['norm_ratio']:.2f}, u {r['u_disp']:.3f} A", fontsize=8.5)
    h, lab = axs[0].get_legend_handles_labels(); fig.legend(h, lab, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Typical (median) structure of each outcome class: per-atom displacement vs distance", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97)); save(fig, "F8_gallery")


def main():
    R, T, pristine = load()
    st = [r for r in R if not r["unstable"]]
    L.extend(["# Failure analysis of the displacement / energy model", "",
              f"Model: `{T['model']}` (current production recipe: team + generated antisites, vacancies and planar faults), "
              "2-seed ensemble per union split. Every structure is predicted by a model that never saw its compound: "
              "team compounds from the 3 union test splits, new compounds = the 119 held-out generated compounds. "
              f"{len(R)} moving structures ({sum(r['set'] == 'team' for r in R)} team, {sum(r['set'] == 'new' for r in R)} new), "
              f"{sum(r['unstable'] for r in R)} of them builder-unstable. Fail = r_disp > {FAIL} or unstable.", "",
              f"Pristine control cells ({len(pristine)}): predicted max |d| median {np.median([r['pred_max'] for r in pristine]):.1e} A, "
              f"max {max(r['pred_max'] for r in pristine):.3f} A — no false motion.", "",
              f"Stable failures: median absolute error norm {np.median([r['err_norm'] for r in st if r['r'] > FAIL]):.2f} A vs "
              f"{np.median([r['err_norm'] for r in st if r['r'] <= FAIL]):.3f} A for ok structures; direction cosine "
              f"{np.median([r['cos'] for r in st if r['r'] > FAIL]):.2f} vs {np.median([r['cos'] for r in st if r['r'] <= FAIL]):.2f}; "
              f"|pred|/|true| {np.median([r['norm_ratio'] for r in st if r['r'] > FAIL]):.2f}.", ""])
    f1_overview(R); f2_magnitude(R); f3_compound(R); f4_chemistry(R); f5_planar(R, T); f6_energy(R); f7_detect(R)
    f8_gallery(R, T["model"])
    rep = os.path.join(HERE, "REPORT.md")
    open(rep, "w").write("\n".join(L) + "\n")
    json.dump([{k: v for k, v in r.items() if not k.startswith("prof_")} for r in R], open(os.path.join(HERE, "table.json"), "w"), default=float)
    print("->", rep)


if __name__ == "__main__":
    main()
