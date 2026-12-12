"""Compare zero-shot vs strain-trained models on the strain test compounds (.venv).
    python displacement/strain/compare.py zeroshot m7 m7c  -> strain/compare.json, strain/COMPARE.md, plots/strain/S2_models.{png,pdf}
Reads strain/eval/<name>_sp{k}.json (eval_strain.py) and the team test metrics of the training runs.
Stable cells only (no rearrangement, no collective cell, host lattice stable at that strain) unless stated.
Training strains: -10,-6,-3,0,3,6,10; all other strains are interpolation.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
TRAIN_S = {-10, -6, -3, 0, 3, 6, 10}
LABEL = {"zeroshot": "current model (zero-shot)", "m7": "+ strain data (all cells)", "m7c": "+ strain data (clean cells)"}
RUN = {"zeroshot": ("runs_full", "dfrecipe_genv1_vac_pl_s0"), "m7": ("runs_strain", "pl_strain7_s0"), "m7c": ("runs_strain", "strain7clean_s0")}
COL = ["#999999", "#E69F00", "#0072B2"]


def load(name):
    rows, summ = [], []
    for k in range(3):
        d = json.load(open(os.path.join(HERE, "eval", f"{name}_sp{k}.json")))
        for r in d["rows"]:
            r["sp"] = k
        rows += d["rows"]; summ.append(d["summary"])
    return rows, summ


def metrics(rows):
    st = [r for r in rows if not r["unstable"]]
    med = lambda s, f: float(np.nanmedian([r[f] for r in s])) if s else np.nan  # noqa: E731
    mae = lambda s: float(np.mean([abs(r["e_def_pred"] - r["e_def"]) for r in s])) if s else np.nan  # noqa: E731
    inter = [r for r in st if r["s"] not in TRAIN_S]; seen = [r for r in st if r["s"] in TRAIN_S]
    return dict(n_stable=len(st), r=med(st, "r"), r_near=med(st, "r_near"), r_far=med(st, "r_far"),
                fail=float(np.mean([r["r"] > 0.3 for r in st])), edef_mae=mae(st), edef_mae_all=mae(rows),
                edef_mae_unstable=mae([r for r in rows if r["unstable"]]),
                r_train_strains=med(seen, "r"), r_interp_strains=med(inter, "r"),
                edef_mae_train_strains=mae(seen), edef_mae_interp_strains=mae(inter),
                edef_mae_frozen=float(np.mean([abs(r["e_def_frozen"] - r["e_def"]) for r in st])),
                edef_mae_r0=float(np.nanmean([abs(r.get("e_def_r0", np.nan) - r["e_def"]) for r in st])),
                edef_mae_unrelaxed=float(np.mean([abs(r["e_def0"] - r["e_def"]) for r in st])))


def team(name):
    d, tag = RUN[name]
    out = {}
    for f in sorted(glob.glob(os.path.join(DISP, d, "results", f"*{tag}_sp?.json"))):
        if name == "zeroshot" and "strain" in f:
            continue
        t = json.load(open(f)).get("test", {})
        for k in ("point_r_disp", "planar_r_disp", "mixed_r_disp", "point_e_rel", "planar_e_rel"):
            out.setdefault(k, []).append(t.get(k, np.nan))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}


def main():
    names = sys.argv[1:] or ["zeroshot", "m7", "m7c"]
    R = {n: load(n)[0] for n in names}
    M = {n: metrics(R[n]) for n in names}
    for n in names:  # per-split spread
        per = [metrics([r for r in R[n] if r["sp"] == k]) for k in range(3)]
        M[n]["per_split"] = {k: [p[k] for p in per] for k in ("r", "fail", "edef_mae")}
        S = load(n)[1]
        M[n]["slope_r2"] = float(np.mean([s["slope_r2"] for s in S])); M[n]["slope_mae"] = float(np.mean([s["slope_mae"] for s in S]))
        M[n]["team"] = team(n)
    S0 = load(names[0])[1]
    base = dict(slope_r2_frozen=float(np.mean([s["slope_r2_frozen"] for s in S0])), slope_r2_unrelaxed=float(np.mean([s["slope_r2_unrelaxed"] for s in S0])))
    json.dump(dict(models=M, baselines=base), open(os.path.join(HERE, "compare.json"), "w"), indent=1)
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    L = ["# Strain scan: zero-shot vs trained with strain data", "",
         "Test = union-split test compounds (never trained on), all 21 strains; 3 splits pooled. Stable = local relaxation, "
         "host lattice stable at that strain. Interpolation strains = not in {-10,-6,-3,0,3,6,10}.", "",
         "| metric | " + " | ".join(LABEL[n] for n in names) + " |", "|---" * (len(names) + 1) + "|"]
    rowsdef = [("stable test cells", "n_stable", str), ("median r_disp (stable)", "r", f3), ("  near field (≤ 8.9 Å)", "r_near", f3),
               ("  far field (> 8.9 Å)", "r_far", f3), ("failure share (r > 0.3)", "fail", f3),
               ("  r at training strains", "r_train_strains", f3), ("  r at interpolation strains", "r_interp_strains", f3),
               ("E_def MAE stable (eV)", "edef_mae", f3), ("  training strains", "edef_mae_train_strains", f3),
               ("  interpolation strains", "edef_mae_interp_strains", f3), ("E_def MAE unstable cells (eV)", "edef_mae_unstable", f3),
               ("E_def MAE all cells (eV)", "edef_mae_all", f3), ("dE_def/dε slope R²", "slope_r2", f3), ("slope MAE (eV/%)", "slope_mae", f3)]
    for lab, k, fm in rowsdef:
        L.append(f"| {lab} | " + " | ".join(fm(M[n][k]) for n in names) + " |")
    m = M[names[0]]
    L += ["", f"Baselines (stable, E_def MAE): unrelaxed {m['edef_mae_unrelaxed']:.3f} eV, colleague's cells {m['edef_mae_frozen']:.3f} eV, "
          f"true 0 % relaxation energy at every strain {m['edef_mae_r0']:.3f} eV. Slope R²: colleague {base['slope_r2_frozen']:.2f}, unrelaxed {base['slope_r2_unrelaxed']:.2f}.",
          "", "## Original test sets (team point/planar/mixed + generated), mean ± std over 3 splits", "",
          "| metric | " + " | ".join(LABEL[n] for n in names) + " |", "|---" * (len(names) + 1) + "|"]
    for k in ("point_r_disp", "planar_r_disp", "mixed_r_disp", "point_e_rel", "planar_e_rel"):
        L.append(f"| {k} | " + " | ".join(f"{M[n]['team'][k][0]:.3f} ± {M[n]['team'][k][1]:.3f}" for n in names) + " |")
    L += ["", "## Unstable cells (excluded above): true E_def and error of the clean-trained model", "",
          "| category | cells | true E_def median (eV) | p5 | median abs. error (eV) | median r_disp |", "|---|---|---|---|---|---|"]
    rr = R[names[-1]]
    for lab, f in (("rearranging (max |d| > 1 Å)", lambda r: r["rearr"]), ("collective (far field > 50 %)", lambda r: r["collective"]),
                   ("local, but host lattice unstable", lambda r: r["host_unstable"] and not r["rearr"] and not r["collective"]),
                   ("stable", lambda r: not r["unstable"])):
        s_ = [r for r in rr if f(r)]; e = np.array([r["e_def"] for r in s_]); p = np.array([r["e_def_pred"] for r in s_])
        L.append(f"| {lab} | {len(s_)} | {np.median(e):.2f} | {np.percentile(e, 5):.1f} | {np.median(abs(e - p)):.3f} | {np.nanmedian([r['r'] for r in s_]):.2f} |")
    open(os.path.join(HERE, "COMPARE.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    plot(names, R)


def plot(names, R):
    os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    S = np.arange(-10, 11)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for j, n in enumerate(names):
        st = [r for r in R[n] if not r["unstable"]]
        r = [np.median([x["r"] for x in st if x["s"] == s]) if any(x["s"] == s for x in st) else np.nan for s in S]
        e = [np.mean([abs(x["e_def_pred"] - x["e_def"]) for x in st if x["s"] == s]) if any(x["s"] == s for x in st) else np.nan for s in S]
        axs[0].plot(S, r, "-o", ms=4, lw=2, color=COL[j], label=LABEL[n]); axs[1].plot(S, e, "-o", ms=4, lw=2, color=COL[j])
        tr = np.array([x["e_def"] for x in st]); pr = np.array([x["e_def_pred"] for x in st])
        axs[2].scatter(tr, pr, s=3, alpha=0.25, color=COL[j], rasterized=True)
    st = [r for r in R[names[0]] if not r["unstable"]]
    for key, lab, ls in (("e_def_frozen", "colleague's cells", "--"), ("e_def_r0", "0 % relaxation energy at all strains", ":")):
        e = [np.nanmean([abs(x.get(key, np.nan) - x["e_def"]) for x in st if x["s"] == s]) for s in S]
        axs[1].plot(S, e, ls, lw=1.5, color="#666666" if ls == "--" else "#000000", label=lab)
    for a in axs[:2]:
        for s in TRAIN_S:
            a.axvline(s, color="#dddddd", lw=6, zorder=0)
        a.set_xlabel("strain (%)  (grey bands: training strains)")
    axs[0].set_ylabel("median r_disp (stable cells)"); axs[0].set_title("(a) positions by strain", fontsize=10)
    axs[1].set_ylabel("E_def MAE (eV)"); axs[1].set_title("(b) defect energy by strain", fontsize=10); axs[1].set_yscale("log")
    lo, hi = np.percentile([x["e_def"] for x in st], [0.5, 99.5])
    axs[2].plot([lo, hi], [lo, hi], color="#666666", lw=1, ls="--"); axs[2].set_xlim(lo, hi); axs[2].set_ylim(lo, hi)
    axs[2].set_xlabel("true E_def (eV)"); axs[2].set_ylabel("predicted E_def (eV)"); axs[2].set_title("(c) defect energy parity (stable test cells)", fontsize=10)
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
    h, l = [], []
    for a in axs[:2]:
        hh, ll = a.get_legend_handles_labels(); h += hh; l += ll
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Strain scan test compounds (unseen): zero-shot vs model trained with strain data", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    os.makedirs(os.path.join(DISP, "plots", "strain"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DISP, "plots", "strain", f"S2_models.{ext}"), dpi=200)
    print("saved S2")


if __name__ == "__main__":
    main()
