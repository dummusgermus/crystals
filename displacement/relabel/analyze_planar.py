"""Relabel check, planar faults: how many labels are not the lowest minimum found? (.venv)
    python displacement/relabel/analyze_planar.py -> relabel/REPORT.md, relabel/table.json, relabel/best_{team,gen}.pkl,
                                                     plots/failure/F12_relabel.{png,pdf}
Reference energy of the label:
  generated cells  the label run itself (ASE protocol, gen_data/planar_v1)
  team cells       our ASE run of the same unrelaxed cell without rattle ("plain"; same protocol as the rattled runs).
                   The LAMMPS label energy is reported separately (protocol agreement).
best = lowest final energy over rattle 0, rattle 1, label+rattle (and plain, team). A label counts as CHANGED if best
is lower by >= 1 meV/atom AND its structure differs (max atom distance > 0.05 A after removing the mean shift).
SADDLE: label+rattle alone already drops by >= 1 meV/atom (the label is not a minimum at all).
"""
import glob
import json
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
TH_E, TH_X = 1.0, 0.05
EDGES = [0, 0.05, 0.1, 0.2, 0.5, 1.0, 99]; BL = ["<0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5", "0.5-1", ">1 (unstable)"]


def disp(p, q, H0, H1):
    """displacement p (cell H1) relative to q (cell H0) in fractional coordinates of each, PBC, mean removed (as the labels)."""
    s = p @ np.linalg.inv(H1) - q @ np.linalg.inv(H0); s -= np.round(s); d = s @ H0
    return d - d.mean(0)


def load(which):
    rows, best = [], {}
    extra = {}  # extra restarts (planar_rattle.py --ids --seeds) for the changed cells
    for f in sorted(glob.glob(os.path.join(HERE, f"extra_{which}_part*.pkl"))):
        for c in pickle.load(open(f, "rb")):
            extra.setdefault(c["id"], []).extend(c["runs"])
    for f in sorted(glob.glob(os.path.join(HERE, f"{which}_part*.pkl"))):
        for c in pickle.load(open(f, "rb")):
            c["runs"] = c["runs"] + extra.get(c["id"], [])
            R = {(r["kind"], r["seed"]): r for r in c["runs"]}
            n = c["n"]
            ref = R[("plain", None)] if which == "team" else None
            e_ref = ref["pe1"] if ref is not None else c["ref_pe1"]
            pos_ref, cell_ref = (ref["pos1"], ref["cell1"]) if ref is not None else (c["label_pos1"], c["label_cell1"])
            b = min(c["runs"], key=lambda r: r["pe1"])
            d_lab = disp(pos_ref, c["pos0"], c["cell0"], cell_ref); d_best = disp(b["pos1"], c["pos0"], c["cell0"], b["cell1"])
            dE = 1000 * (b["pe1"] - e_ref) / n
            dx = float(np.linalg.norm(d_best - d_lab, axis=1).max())
            lr = R.get(("label+rattle", 0))
            comp, seq = c["id"].split("_", 1)
            rat = [r for r in c["runs"] if r["kind"] == "rattle"]
            row = dict(set=which, n_rattle=len(rat), rattle_at_best=sum(1000 * (r["pe1"] - b["pe1"]) / n < TH_E for r in rat), id=c["id"], compound=comp, seq=seq, n=n, dE_best=dE, dx=dx,
                       changed=bool(dE <= -TH_E and dx > TH_X),
                       saddle=bool(lr is not None and 1000 * (lr["pe1"] - e_ref) / n <= -TH_E),
                       best_kind=f"{b['kind']}{'' if b['seed'] is None else b['seed']}",
                       max_d_label=float(np.linalg.norm(d_lab, axis=1).max()), max_d_best=float(np.linalg.norm(d_best, axis=1).max()),
                       dE_label_relax=(e_ref - (c["ref_pe0"] if c.get("ref_pe0") is not None else (ref["pe_start"] if ref else np.nan))) / n * 1000)
            if which == "team":
                row["lammps_vs_ase"] = 1000 * (c["ref_pe1"] - ref["pe1"]) / n
            rows.append(row)
            best[c["id"]] = dict(pos1=b["pos1"], cell1=b["cell1"], pe1=b["pe1"], kind=row["best_kind"], changed=row["changed"])
    return rows, best


def main():
    allrows = []
    L = ["# Relabel check: planar faults with symmetry-breaking restarts", "",
         f"GRACE, label protocol; restarts: unrelaxed + rattle (σ 0.02 Å, 2 seeds), relaxed label + rattle. "
         f"Changed = best minimum lower by ≥ {TH_E} meV/atom and structure differs by > {TH_X} Å. Saddle = the rattled label itself drops.", ""]
    for which in ("team", "gen"):
        rows, best = load(which)
        if not rows:
            continue
        pickle.dump(best, open(os.path.join(HERE, f"best_{which}.pkl"), "wb"), protocol=4)
        allrows += rows
        ch = [r for r in rows if r["changed"]]
        L += [f"## {'team planar data' if which == 'team' else 'generated planar data (gen_v1)'}: {len(rows)} cells, "
              f"{len({r['compound'] for r in rows})} compounds", ""]
        if which == "team":
            la = np.array([r["lammps_vs_ase"] for r in rows])
            L.append(f"- Protocol check: LAMMPS label vs our ASE run from the same cell: |ΔE| < 1 meV/atom for {np.mean(np.abs(la) < 1):.0%} "
                     f"(median {np.median(la):+.2f} meV/atom; LAMMPS lower by ≥ 1 for {np.mean(la <= -1):.0%}, higher for {np.mean(la >= 1):.0%}).")
        L += [f"- **Changed labels: {len(ch)} ({len(ch) / len(rows):.1%})** in {len({r['compound'] for r in ch})} compounds; "
              f"saddle labels {sum(r['saddle'] for r in rows)} ({np.mean([r['saddle'] for r in rows]):.1%}).",
              (f"- Energy gain of the changed ones: median {np.median([r['dE_best'] for r in ch]):.1f} meV/atom "
               f"(p90 {np.percentile([r['dE_best'] for r in ch], 10):.1f}); structure moves by median {np.median([r['dx'] for r in ch]):.2f} Å; "
               f"new max |d| median {np.median([r['max_d_best'] for r in ch]):.2f} Å vs old {np.median([r['max_d_label'] for r in ch]):.2f} Å; "
               f"{sum(r['max_d_best'] > 1 for r in ch)} become > 1 Å (rearranging).") if ch else "- none changed.", "",
              (f"- Robustness of the new minimum (changed cells): restarts from the unrelaxed cell that reach it "
               f"(within {TH_E} meV/atom): " + ", ".join(f"{k} of {m}: {np.mean([r['rattle_at_best'] == k for r in ch]):.0%}"
               for m in sorted({r['n_rattle'] for r in ch}) for k in range(m + 1)) + ".") if ch else "", "",
              "| old label max \\|d\\| | n | changed | saddle |", "|---|---|---|---|"]
        for lo, hi, bl in zip(EDGES[:-1], EDGES[1:], BL):
            s = [r for r in rows if lo <= r["max_d_label"] < hi]
            if s:
                L.append(f"| {bl} | {len(s)} | {np.mean([r['changed'] for r in s]):.0%} | {np.mean([r['saddle'] for r in s]):.0%} |")
        comp = {}
        for r in rows:
            comp.setdefault(r["compound"], []).append(r["changed"])
        top = sorted(((np.mean(v), len(v), k) for k, v in comp.items() if np.mean(v) > 0), reverse=True)[:15]
        L += ["", f"Compounds with changed labels: {sum(np.mean(v) > 0 for v in comp.values())} of {len(comp)}. Most affected: " +
              ", ".join(f"{k} {m:.0%} of {n}" for m, n, k in top), ""]
    json.dump(allrows, open(os.path.join(HERE, "table.json"), "w"), indent=0)
    open(os.path.join(HERE, "REPORT.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    plot(allrows)


def plot(rows):
    os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C = {"team": "#0072B2", "gen": "#E69F00"}; N = {"team": "team planar data", "gen": "generated planar data"}
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axs[0]
    for w in ("team", "gen"):
        s = [r for r in rows if r["set"] == w]
        if s:
            g = np.clip(-np.array([r["dE_best"] for r in s]), 1e-3, None)
            ax.hist(g, bins=np.logspace(-3, 3, 50), histtype="step", lw=1.8, color=C[w], label=f"{N[w]} (n {len(s)})")
    ax.axvline(TH_E, color="#666666", ls="--", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("energy below the label (meV/atom)"); ax.set_ylabel("cells"); ax.set_title("(a) how much lower the best minimum is", fontsize=10)
    ax = axs[1]; x = np.arange(len(BL)); w_ = 0.38
    for j, w in enumerate(("team", "gen")):
        s = [r for r in rows if r["set"] == w]
        f = [np.mean([r["changed"] for r in s if lo <= r["max_d_label"] < hi]) if any(lo <= r["max_d_label"] < hi for r in s) else np.nan
             for lo, hi in zip(EDGES[:-1], EDGES[1:])]
        ax.bar(x + (j - 0.5) * w_, f, w_ * 0.92, color=C[w], label=N[w])
    ax.set_xticks(x); ax.set_xticklabels(BL, fontsize=8, rotation=15); ax.set_xlabel("old label max |d| (Å)")
    ax.set_ylabel("share of labels changed"); ax.set_title("(b) changed labels by relaxation size", fontsize=10)
    ax = axs[2]
    for w in ("team", "gen"):
        s = [r for r in rows if r["set"] == w and r["changed"]]
        if s:
            ax.scatter([r["max_d_label"] for r in s], [r["max_d_best"] for r in s], s=10, alpha=0.6, color=C[w], label=N[w])
    ax.plot([1e-3, 10], [1e-3, 10], color="#666666", ls="--", lw=1); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("old label max |d| (Å)"); ax.set_ylabel("new label max |d| (Å)"); ax.set_title("(c) changed labels: relaxation size old vs new", fontsize=10)
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Relabel check: GRACE restarts with a small random displacement find lower minima for some planar labels", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DISP, "plots", "failure", f"F12_relabel.{ext}"), dpi=200)
    print("saved F12")


if __name__ == "__main__":
    main()
