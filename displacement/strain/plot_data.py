"""S1: the strain scan after our relaxations (.venv): python displacement/strain/plot_data.py -> plots/strain/S1_data.{png,pdf}"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
R = json.load(open(os.path.join(HERE, "table.json")))
S = sorted({r["s"] for r in R}); XS = ["H", "Cr", "Fe", "Co", "Ni"]
fig, axs = plt.subplots(1, 3, figsize=(16, 5.6))
ax = axs[0]
for i, x in enumerate(XS):
    ax.plot(S, [np.mean([r["unstable"] for r in R if r["X"] == x and r["s"] == s]) for s in S], "-o", ms=4, lw=2, color=OI[i], label=f"X = {x}")
ax.plot(S, [np.mean([(not r["unstable"]) and r["far_frac"] > 0.5 for r in R if r["s"] == s]) for s in S], "--", lw=2, color="#666666",
        label="collective (far field > 50 % of |d|², max|d| < 1 Å), all X")
ax.set_xlabel("strain (%)"); ax.set_ylabel("share of cells"); ax.set_title("(a) max |d| > 1 Å (rearranging) by substituent", fontsize=10)
ax = axs[1]
ex = [r for r in R if r["system"] == "Ag-Be-57347" and r["case"] == "Co_on_B"]; ex.sort(key=lambda r: r["s"])
s_ = [r["s"] for r in ex]
ax.plot(s_, [r["e_def0"] for r in ex], "-s", ms=4, lw=2, color=OI[3], label="unrelaxed (substitution in the strained pristine)")
ax.plot(s_, [r["e_def_frozen"] for r in ex], "-^", ms=4, lw=2, color=OI[1], label="colleague's cells (0 % minimum, scaled)")
ax.plot(s_, [r["e_def"] for r in ex], "-o", ms=4, lw=2, color=OI[0], label="our relaxation at each strain")
ax.set_xlabel("strain (%)"); ax.set_ylabel("E_def = E(defect) − E(pristine) (eV)"); ax.set_title("(b) example: Ag-Be, Co on B", fontsize=10)
ax = axs[2]
st = [r for r in R if not r["unstable"] and r["far_frac"] <= 0.5]
q = lambda p: [np.percentile([r["e_def_frozen"] - r["e_def"] for r in st if r["s"] == s], p) for s in S]  # noqa: E731
ax.fill_between(S, q(10), q(90), color=OI[0], alpha=0.25, label="10–90 %")
ax.plot(S, q(50), "-o", ms=4, lw=2, color=OI[0], label="median")
ax.set_yscale("log"); ax.set_xlabel("strain (%)"); ax.set_ylabel("E_frozen − E_relaxed (eV)")
ax.set_title("(c) energy error of the unrelaxed strained cells (stable, local)", fontsize=10)
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
for a in axs:
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8)
fig.suptitle(f"Strain scan after proper relaxation: {len(R)} cells, {sum(not r['unstable'] for r in R)} with max|d| < 1 Å", fontsize=11)
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(DISP, "plots", "strain", f"S1_data.{ext}"), dpi=200)
print("saved S1")
