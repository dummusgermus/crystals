"""Feature importance from the leave-group-out runs (runs_feat, tasks_feat.txt; train_disp --ablate).
Reads failure/feat.json (compare_large.py with failure/feat_variants.json) and plots, per removed group or bundle,
the change of the median r_disp and of the median relative ΔE vs the full model, per split (paired), for team
test compounds and the 119 new compounds.
    python displacement/failure/feat_importance.py -> failure/feat_importance.md, plots/failure/F11_feature_importance.{png,pdf}

Redundancy check: a bundle whose removal hurts much more than the sum of its single groups = groups that cover for
each other (each looks unimportant alone).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
GROUPS = ["own", "partner", "role", "bondchem", "pe0", "force", "defect", "cyc"]
BUNDLES = {"chem": ["own", "partner", "role", "bondchem"], "local": ["pe0", "force"], "struct": ["defect", "cyc"],
           "all": GROUPS}
LAB = {"own": "own-element descriptors", "partner": "partner-element descriptors", "role": "A/B site role",
       "bondchem": "bond chemistry (d/(r_i+r_j), |ΔEN|)", "pe0": "initial per-atom energy", "force": "initial forces",
       "defect": "defect / fault location", "cyc": "ring (cycle) counts", "chem": "ALL chemistry (4 groups)",
       "local": "ALL local physics (energy + forces)", "struct": "ALL structure (defect + rings)", "all": "everything (geometry only)"}
SETS = [("team", "point"), ("team", "planar"), ("team", "mixed"), ("new", "point"), ("new", "planar")]


def main():
    S = json.load(open(os.path.join(HERE, "feat.json")))
    keys = GROUPS + list(BUNDLES)
    res = {}
    for s, d in SETS:
        for met, tag in (("median r_disp", "r"), ("median ΔE rel.", "e")):
            v = S.get(f"{s}|{d}|{met}")
            if v is None:
                continue
            base = np.array(v["base"], float)
            for k in keys:
                if k in v:
                    x = np.array(v[k], float)
                    res[(s, d, tag, k)] = (x - base) / base  # relative change, per split
    L = ["# Feature importance (leave-group-out, paired over 3 union splits)", "",
         "Relative change of the median error when a feature group is removed (+ = worse). Mean over splits; "
         "brackets: splits worse than the full model.", ""]
    for tag, name in (("r", "positions: median r_disp"), ("e", "energy: median relative ΔE")):
        L += [f"## {name}", "", "| removed | " + " | ".join(f"{s} {d}" for s, d in SETS) + " |", "|---|" + "---|" * len(SETS)]
        for k in keys:
            cells = []
            for s, d in SETS:
                x = res.get((s, d, tag, k))
                cells.append("–" if x is None else f"{100 * np.mean(x):+.0f}% ({int(np.sum(x > 0))}/3)")
            L.append(f"| {LAB[k]} | " + " | ".join(cells) + " |")
        L += ["", "Redundancy (bundle vs sum of its single groups, mean over sets):", ""]
        for b, members in BUNDLES.items():
            if b == "all":
                continue
            tot = np.mean([np.mean(res[(s, d, tag, b)]) for s, d in SETS if (s, d, tag, b) in res])
            parts = np.mean([sum(np.mean(res[(s, d, tag, m)]) for m in members) for s, d in SETS if (s, d, tag, b) in res])
            L.append(f"- {LAB[b]}: removing together {100 * tot:+.0f}%, sum of singles {100 * parts:+.0f}%")
        L.append("")
    open(os.path.join(HERE, "feat_importance.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    plot(res, keys)


def plot(res, keys):
    os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    COL = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 7), sharey=True)
    y = np.arange(len(keys))[::-1]
    for ax, (tag, title) in zip(axs, (("r", "positions (median r_disp)"), ("e", "energy (median relative ΔE)"))):
        h = 0.8 / len(SETS)
        for j, (s, d) in enumerate(SETS):
            m = [np.mean(res[(s, d, tag, k)]) * 100 if (s, d, tag, k) in res else np.nan for k in keys]
            lo = [np.min(res[(s, d, tag, k)]) * 100 if (s, d, tag, k) in res else np.nan for k in keys]
            hi = [np.max(res[(s, d, tag, k)]) * 100 if (s, d, tag, k) in res else np.nan for k in keys]
            yy = y + (len(SETS) / 2 - j - 0.5) * h
            ax.barh(yy, m, h * 0.9, color=COL[j], label=f"{'team test' if s == 'team' else 'new compounds'}: {d}")
            ax.errorbar(m, yy, xerr=[np.subtract(m, lo), np.subtract(hi, m)], fmt="none", ecolor="#333333", lw=0.7, capsize=1.5)
        ax.axvline(0, color="#666666", lw=0.8)
        ax.axhline(len(BUNDLES) - 0.5, color="#bbbbbb", lw=0.8, ls="--")
        ax.set_xlabel("change of the median error when removed (%, + = worse)"); ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", alpha=0.3)
        ax.set_xscale("symlog", linthresh=10)
    axs[0].set_yticks(y); axs[0].set_yticklabels([LAB[k] for k in keys], fontsize=9)
    h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Feature importance: leave one group out (top) and whole bundles out (below the dashed line); bars = mean of 3 splits, whiskers = range", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DISP, "plots", "failure", f"F11_feature_importance.{ext}"), dpi=200)
    print("saved F11")


if __name__ == "__main__":
    main()
