"""Hybrid test, stage 3 (.venv): does starting GRACE from the model prediction save steps, and does it reach the
same minimum as the cold start from the unrelaxed cell?
    python displacement/failure/warm_analyze.py -> failure/warm/REPORT.md, warm/table.json, plots/failure/F10_warm_start.{png,pdf}
Per cell: cold / warm steps; energy at the warm start relative to the cold path (share of the relaxation energy
already recovered by the prediction); final-energy difference (warm - cold, meV/atom); max position difference of
the two final structures (A, PBC, after removing the mean shift); r_disp of the prediction.
"""
import glob
import json
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); W = os.path.join(HERE, "warm")
EDGES = [0, 0.05, 0.1, 0.2, 0.5, 1.0, 99]; BL = ["<0.05", "0.05-0.1", "0.1-0.2", "0.2-0.5", "0.5-1", "unstable (>1)"]
SAME_E = 1.0  # meV/atom: same minimum if |E_warm - E_cold| below this and positions agree to 0.05 A


def pbc_diff(p, q, H):
    s = (p - q) @ np.linalg.inv(H); s -= np.round(s); d = s @ H
    return d - d.mean(0)


def main():
    inp = {c["id"]: c for c in pickle.load(open(os.path.join(W, "inputs.pkl"), "rb"))["cells"]}
    rows = []
    for f in sorted(glob.glob(os.path.join(W, "warm_part*.pkl"))):
        for w in pickle.load(open(f, "rb")):
            c = inp[w["id"]]; n = len(c["types"])
            dE_cold = c["cold_pe1"] - c["pe0"]
            dpos = pbc_diff(w["warm_pos1"], c["cold_pos1"], c["cold_cell1"])
            yt, yp = c["d_true"], c["d_pred"]
            rows.append(dict(folder=c["folder"], n=n, max_disp=c["max_disp"], unstable=c["unstable"],
                             r=float(np.linalg.norm(yp - yt) / max(np.linalg.norm(yt), 1e-9)),
                             cold=c["cold_steps"], warm=w["warm_steps"], cold_conv=c["cold_conv"], warm_conv=bool(w["warm_conv"]),
                             recovered=float((w["warm_pe_start"] - c["pe0"]) / dE_cold) if dE_cold < -1e-4 else np.nan,
                             dE_final=1000 * (w["warm_pe1"] - c["cold_pe1"]) / n, dpos=float(np.linalg.norm(dpos, axis=1).max()),
                             sec=w["sec"]))
    for r in rows:
        r["same"] = bool(abs(r["dE_final"]) < SAME_E and r["dpos"] < 0.05)
        r["lower"] = bool(r["dE_final"] <= -SAME_E)
        r["fail"] = bool(r["r"] > 0.3 or r["unstable"])
        r["bin"] = int(np.searchsorted(EDGES, r["max_disp"], side="right") - 1) if not r["unstable"] else len(BL) - 1
    json.dump(rows, open(os.path.join(W, "table.json"), "w"), indent=0)
    L = ["# Hybrid test: GRACE warm start from the model prediction", "",
         f"{len(rows)} planar-fault cells of the 119 held-out new compounds (model never saw the compound). "
         "Cold = GRACE from the unrelaxed cell (the label run), warm = GRACE from unrelaxed + predicted displacement; "
         "same protocol (c vector + positions, FIRE then LBFGS, fmax 1e-3 eV/Å). "
         f"Same minimum: |ΔE_final| < {SAME_E} meV/atom and max position difference < 0.05 Å.", "",
         "| true max \\|d\\| | n | model fails | median steps cold | median steps warm | median saved | relax. energy recovered at start | same minimum | warm lower by ≥ 1 meV/at | warm higher by ≥ 1 meV/at |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    groups = [(b, [r for r in rows if r["bin"] == b]) for b in range(len(BL))] + [("all", rows)]
    for b, s in groups:
        if not s:
            continue
        name = BL[b] if b != "all" else "**all**"
        saved = [1 - r["warm"] / r["cold"] for r in s if r["cold"] > 0]
        L.append(f"| {name} | {len(s)} | {np.mean([r['fail'] for r in s]):.0%} | {np.median([r['cold'] for r in s]):.0f} | "
                 f"{np.median([r['warm'] for r in s]):.0f} | {np.median(saved):.0%} | {np.nanmedian([r['recovered'] for r in s]):.0%} | "
                 f"{np.mean([r['same'] for r in s]):.0%} | {np.mean([r['lower'] for r in s]):.0%} | "
                 f"{np.mean([r['dE_final'] >= SAME_E for r in s]):.0%} |")
    L += ["", "By model outcome:", "", "| group | n | median steps cold | median steps warm | total steps warm / cold | same minimum |", "|---|---|---|---|---|---|"]
    for name, s in (("model good (r ≤ 0.3, stable)", [r for r in rows if not r["fail"]]), ("model fails", [r for r in rows if r["fail"]])):
        L.append(f"| {name} | {len(s)} | {np.median([r['cold'] for r in s]):.0f} | {np.median([r['warm'] for r in s]):.0f} | "
                 f"{sum(r['warm'] for r in s) / max(sum(r['cold'] for r in s), 1):.2f} | {np.mean([r['same'] for r in s]):.0%} |")
    L += ["", f"Total GRACE steps: cold {sum(r['cold'] for r in rows)}, warm {sum(r['warm'] for r in rows)} "
          f"({sum(r['warm'] for r in rows) / sum(r['cold'] for r in rows):.2f}×). Not converged: cold {sum(not r['cold_conv'] for r in rows)}, "
          f"warm {sum(not r['warm_conv'] for r in rows)}."]
    open(os.path.join(W, "REPORT.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    plot(rows)


def plot(rows):
    os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    OI = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    ax = axs[0]
    for b in range(len(BL)):
        s = [r for r in rows if r["bin"] == b]
        if s:
            ax.scatter([r["cold"] for r in s], [r["warm"] for r in s], s=9, alpha=0.6, color=OI[b], label=f"max|d| {BL[b]} Å")
    m = max(max(r["cold"] for r in rows), max(r["warm"] for r in rows))
    ax.plot([1, m], [1, m], color="#666666", lw=1, ls="--"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("GRACE steps from the unrelaxed cell"); ax.set_ylabel("GRACE steps from the prediction")
    ax.set_title("(a) steps per cell (below the line = saved)", fontsize=10)
    x = np.arange(len(BL)); s_b = [[r for r in rows if r["bin"] == b] for b in range(len(BL))]
    ax = axs[1]
    ax.bar(x - 0.2, [np.median([1 - r["warm"] / r["cold"] for r in s if r["cold"] > 0]) if s else np.nan for s in s_b], 0.4, color="#0072B2", label="median share of steps saved")
    ax.bar(x + 0.2, [np.nanmedian([r["recovered"] for r in s]) if s else np.nan for s in s_b], 0.4, color="#E69F00", label="relaxation energy recovered at start")
    ax.axhline(0, color="#666666", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(BL, fontsize=8, rotation=15)
    ax.set_title("(b) what the prediction buys, by true max |d|", fontsize=10); ax.set_xlabel("true max |d| (Å)")
    ax = axs[2]
    same = [np.mean([r["same"] for r in s]) if s else np.nan for s in s_b]
    low = [np.mean([r["lower"] for r in s]) if s else np.nan for s in s_b]
    high = [np.mean([r["dE_final"] >= SAME_E for r in s]) if s else np.nan for s in s_b]
    other = [1 - a - b - c if s else np.nan for a, b, c, s in zip(same, low, high, s_b)]
    bot = np.zeros(len(BL))
    for v, col, lab in ((same, "#009E73", "same minimum"), (other, "#999999", "same energy, other positions"),
                        (low, "#56B4E9", "warm start ends lower"), (high, "#D55E00", "warm start ends higher")):
        v = np.nan_to_num(np.array(v, float)); ax.bar(x, v, 0.7, bottom=bot, color=col, label=lab, edgecolor="white", linewidth=1); bot += v
    ax.set_xticks(x); ax.set_xticklabels(BL, fontsize=8, rotation=15); ax.set_ylim(0, 1); ax.set_xlabel("true max |d| (Å)")
    ax.set_title("(c) final structure vs the cold start", fontsize=10)
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
    h1, l1 = axs[0].get_legend_handles_labels(); h2, l2 = axs[1].get_legend_handles_labels(); h3, l3 = axs[2].get_legend_handles_labels()
    fig.legend(h1 + h2 + h3, l1 + l2 + l3, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Hybrid: GRACE started from the model prediction (planar faults, 119 unseen compounds)", fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DISP, "plots", "failure", f"F10_warm_start.{ext}"), dpi=200)
    print("saved F10")


if __name__ == "__main__":
    main()
