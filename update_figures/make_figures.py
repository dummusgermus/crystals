"""Figures for UPDATES.md: one or more figures per step (A1 ... GREEN), showing what each step bought.
    .venv/bin/python update_figures/make_figures.py   -> update_figures/<step>_*.png/.pdf + copies of existing detail figures

Sources:
  Part A: the study JSONs (atom_encoding_sweep_long, plateau_study, arch_sweep/confirm, loss_sweep, production_retrain,
          ensemble_study).
  Part B: the numbers documented in displacement/RESULTS.md and SUMMARY.md (from runs_p*, runs_joint, runs_energy,
          runs_unified, runs_separate, runs_gen, runs_full, energy_compare/results.json, bench_data/bench_summary.json).
  Part C: displacement/strain/table.json, host_unstable.json, eval/*.json, compare.json.
"""
import json
import os
import shutil

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(ROOT, "update_figures"); D = os.path.join(ROOT, "displacement")
os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito
BEFORE, AFTER, ORANGE, GREEN, VERM, PINK = "#999999", "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5})
INDEX = []


def J(*p):
    return json.load(open(os.path.join(ROOT, *p)))


def save(fig, name, caption, legend_axes=None, ncol=4):
    if legend_axes is not None:
        h, lab = [], []
        for a in np.atleast_1d(legend_axes):
            for hh, ll in zip(*a.get_legend_handles_labels()):
                if ll not in lab:
                    h.append(hh); lab.append(ll)
        if h:
            fig.legend(h, lab, loc="lower center", ncol=ncol, frameon=False)
            fig.tight_layout(rect=(0, 0.08, 1, 0.94))
        else:
            fig.tight_layout(rect=(0, 0, 1, 0.94))
    else:
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=180)
    plt.close(fig); INDEX.append((name, caption)); print("saved", name)


def copy(src, name, caption):
    src = os.path.join(ROOT, src)
    if os.path.exists(src):
        shutil.copy(src, os.path.join(OUT, f"{name}.png")); INDEX.append((name, caption + " (existing figure, copied)")); print("copied", name)


def before_after(ax, labels, before, after, blab="before", alab="after", fmt="{:.3f}", lower_better=True, colors=(BEFORE, AFTER)):
    x = np.arange(len(labels)); w = 0.38
    b1 = ax.bar(x - w / 2, before, w * 0.95, color=colors[0], label=blab)
    b2 = ax.bar(x + w / 2, after, w * 0.95, color=colors[1], label=alab)
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, max(max(before), max(after)) * 1.18)


def grouped(ax, labels, series, names, colors, fmt="{:.3f}"):
    x = np.arange(len(labels)); n = len(series); w = 0.8 / n
    for i, (s, nm, c) in enumerate(zip(series, names, colors)):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, s, w * 0.92, color=c, label=nm)
        for b in bars:
            if np.isfinite(b.get_height()):
                ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, np.nanmax(np.array(series, dtype=float)) * 1.18)


def delta_bars(ax, labels, vals, wins=None, unit="pp"):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=[AFTER if v < 0 else VERM for v in vals], height=0.6)
    for yy, v, w in zip(y, vals, wins or [None] * len(vals)):
        ax.annotate(f"{v:+.1f} {unit}" + (f"  ({w})" if w else ""), (v, yy), xytext=(-4 if v < 0 else 4, 0), textcoords="offset points",
                    ha="right" if v < 0 else "left", va="center", fontsize=8)
    ax.axvline(0, color="#333333", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    lo = min(min(vals), 0); hi = max(max(vals), 0); span = hi - lo
    ax.set_xlim(lo - 0.45 * span, hi + 0.45 * span + 1e-9)


# ============================== Part A ==============================
def A1():
    d = J("atom_encoding_sweep_long", "ranking_encoding.json")["all"]
    best = [x for x in d if x["variant"] == "pair_props_edge"][0]
    S = best["settings"]; order = ["random/point/cgcnn", "random/point/transformer", "random/planar/cgcnn", "random/planar/transformer",
                                   "chem/point/cgcnn", "chem/point/transformer", "chem/planar/cgcnn", "chem/planar/transformer"]
    lab = [k.replace("random", "random split").replace("chem", "unseen chemistry").replace("/", " · ").replace("transformer", "Transformer").replace("cgcnn", "CGCNN") for k in order]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
    delta_bars(axs[0], lab, [S[k]["d_rtot_pp"] for k in order], [S[k]["wins"] + " seeds" for k in order])
    axs[0].set_xlabel("change in R_tot vs old type-1/2 label (percentage points; negative = better)")
    axs[0].set_title("(a) element-aware encoding, per setting (2000-epoch runs, paired seeds)")
    names = [x["variant"] for x in d]; v = [x["mean_d_rtot_pp"] for x in d]; m = [x["mean_d_mae_pct"] for x in d]
    grouped(axs[1], names, [[-a for a in v], [-a for a in m]], ["R_tot improvement (pp)", "MAE improvement (%)"], [AFTER, ORANGE], fmt="{:.1f}")
    axs[1].set_title("(b) top encodings, mean over 8 settings (higher = better)")
    axs[1].set_xticklabels([f"{x['variant']}\n{x['settings_improved_rtot']}/8 settings better" for x in d], fontsize=8)
    fig.suptitle("A1  Element-aware atom encoding (pair_props_edge): R_tot −11 pp, MAE −14 %, better in 8 of 8 settings")
    save(fig, "A1_element_encoding", "Per-setting R_tot change of pair_props_edge vs the old type-1/2 label; mean gain of the top encodings.", axs[1], 2)
    copy("atom_encoding_sweep/best_encodings_vs_current.png", "A1_detail_encodings_vs_current", "Encoding sweep: best encodings vs current")


def A2():
    p = J("plateau_study", "analysis.json"); c = J("plateau_study", "analysis_confirm.json")
    order = ["base", "lr1e-3", "lr5e-4", "clip", "cos", "pat30", "msewu", "bn", "rob", "combo", "combo-rob"]
    r = [p[k]["ckpt_rtot"]["rtot"] for k in order]; m = [p[k]["ckpt_rtot"]["mae"] for k in order]
    stuck = [p[k]["stuck"] for k in order]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    cols = [BEFORE if k == "base" else AFTER if k == "combo-rob" else "#C9D7E8" for k in order]
    for ax, vals, yl in ((axs[0], r, "R_tot (%)"), (axs[1], m, "per-atom MAE (meV/atom)")):
        ax.bar(range(len(order)), vals, color=cols)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.1f}", (i, v), ha="center", va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=45, ha="right", fontsize=8); ax.set_ylabel(yl)
    axs[0].set_title("(a) planar CGCNN, 12 runs per variant: total-energy error")
    axs[1].set_title("(b) per-atom error (grey = old recipe, blue = adopted)")
    k = ["cgcnn/planar/combo-rob", "cgcnn/point/combo-rob", "transformer/point/rob"]
    lab = ["CGCNN planar\n(new recipe)", "CGCNN point\n(new recipe)", "Transformer point\n(robust scaling)"]
    before_after(axs[2], lab, [c[x]["base"][0] for x in k], [c[x]["var"][0] for x in k], "old recipe", "new recipe", fmt="{:.1f}")
    axs[2].set_ylabel("R_tot (%)"); axs[2].set_title("(c) confirmation runs (12 paired runs each)")
    fig.suptitle(f"A2  Plateau fix (lr 1e-3 + clipping + cosine + median/MAD scaling): planar CGCNN R_tot 49.8 → 26.9 %, stuck runs {stuck[0]} → {stuck[-1]} of 12")
    save(fig, "A2_plateau_fix", "Plateau study (11 recipes) and confirmation: the combined fix halves the planar error.", axs[2], 2)
    copy("plateau_study/plateau_results.png", "A2_detail_plateau_results", "Plateau study overview")


def A3():
    a = J("arch_sweep", "confirm", "ranking_variant.json")["cgcnn"]
    best = [x for x in a if x["variant"] == "L4-rbf16"][0]; S = best["settings"]
    order = ["random/point/cgcnn", "random/planar/cgcnn", "chem/point/cgcnn", "chem/planar/cgcnn"]
    lab = [k.replace("random", "random split").replace("chem", "unseen chemistry").replace("/cgcnn", "").replace("/", " · ") for k in order]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    delta_bars(axs[0], lab, [S[k]["d_rtot_pp"] for k in order], [S[k]["wins"] + " seeds" for k in order])
    axs[0].set_xlabel("change in R_tot vs 2-layer CGCNN (pp)"); axs[0].set_title("(a) 4 layers + 16 RBF, per setting (9 seeds)")
    names = [x["variant"] for x in a]
    grouped(axs[1], names, [[-x["mean_d_rtot_pp"] for x in a], [-x["mean_d_mae_pct"] for x in a]], ["R_tot improvement (pp)", "MAE improvement (%)"], [AFTER, ORANGE], fmt="{:.1f}")
    axs[1].set_title("(b) candidates vs 2 layers (higher = better); L4-rbf16 adopted")
    fig.suptitle("A3  Deeper CGCNN with radial-basis distances: R_tot −4.2 pp, MAE −11.5 %")
    save(fig, "A3_deeper_cgcnn", "CGCNN 4 layers + 16 RBF vs 2 layers, paired over 9 seeds.", axs[1], 2)
    copy("arch_sweep/arch_results.png", "A3_detail_arch_results", "Architecture sweep overview")


def A4():
    l = J("loss_sweep", "analysis_confirm.json")
    keys = [("transformer/point/random/lamx3", "point, random\nλ 0.02→0.06"), ("transformer/point/chem/lamx3", "point, unseen chem.\nλ 0.02→0.06"),
            ("transformer/planar/random/lamx30", "planar, random\nλ 0.01→0.3"), ("transformer/planar/chem/lamx30", "planar, unseen chem.\nλ 0.01→0.3")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    before_after(ax, [k[1] for k in keys], [l[k[0]]["base_rtot"] for k in keys], [l[k[0]]["var_rtot"] for k in keys], "old λ", "new λ", fmt="{:.1f}")
    for i, k in enumerate(keys):
        ax.annotate(f"{int(l[k[0]]['wins'])}/9 seeds better", (i, 0), xytext=(0, -34), textcoords="offset points", ha="center", fontsize=8, color="#555555")
    ax.set_ylabel("R_tot (%)"); ax.set_title("Graph Transformer, 9 paired seeds")
    fig.suptitle("A4  Higher total-energy loss weight (Transformer): planar R_tot 36.5 → 9.8 % (random), 51.9 → 28.9 % (unseen chemistry)")
    save(fig, "A4_loss_weight", "Transformer with the raised total-energy weight λ vs the old λ.", ax, 2)


def A5():
    r = J("production_retrain", "comparison.json")
    keys = ["point_cgcnn", "planar_cgcnn", "point_transformer", "planar_transformer"]; lab = ["CGCNN point", "CGCNN planar", "Transformer point", "Transformer planar"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, met, yl in ((axs[0], "val_mae", "per-atom MAE (meV/atom)"), (axs[1], "val_r_tot_graph_median", "R_tot (%)")):
        # the 16.11. retrain = seeds 0-2 (seeds 3-4 were added later for the ensemble mode)
        before_after(ax, lab, [r[k][met]["old"] for k in keys], [np.mean(r[k][met]["new"][:3]) for k in keys], "old production", "retrained (mean of 3 seeds)", fmt="{:.1f}")
        for i, k in enumerate(keys):
            ax.scatter(np.full(3, i + 0.45), r[k][met]["new"][:3], s=12, color="#003C64", zorder=3, label="single retrained seeds")
        ax.set_ylabel(yl)
    axs[0].set_title("(a) per-atom error, delivery validation set"); axs[1].set_title("(b) total-energy error")
    fig.suptitle("A5  Production retrain with A1–A4 (deployed 16.11.): per-atom error roughly halved, total-energy error 2–6× lower")
    save(fig, "A5_production_retrain", "Old vs retrained production models on the delivery validation set (dots: single seeds).", axs[0], 3)
    copy("production_retrain/retrain_results.png", "A5_detail_retrain_results", "Production retrain overview")


def A6():
    e = J("ensemble_study", "analysis.json")
    keys = [k for k in e if "/cross/" not in k]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    K = [1, 2, 3, 4, 5]
    for ax, met, yl in ((axs[0], "rtot_full", "change in R_tot vs single model (pp)"), (axs[1], "mae", "change in MAE vs single model (%)")):
        allc = []
        for k in keys:
            s = np.mean([x[met] for x in e[k]["single_all"]])
            c = [0.0] + [(e[k][f"ens-{n}"][met] - s) * (1 if met != "mae" else 100 / s) for n in K[1:]]
            allc.append(c); ax.plot(K, c, color="#C9D7E8", lw=1)
        ax.plot(K, np.mean(allc, 0), "-o", color=AFTER, lw=2.5, label="mean over 24 splits")
        ax.plot([], [], color="#C9D7E8", lw=1, label="single split"); ax.axhline(0, color="#333333", lw=0.8)
        bv = [(e[k]["best-val"][met] - np.mean([x[met] for x in e[k]["single_all"]])) * (1 if met != "mae" else 100 / np.mean([x[met] for x in e[k]["single_all"]])) for k in keys]
        ax.scatter([1.0], [np.mean(bv)], marker="x", s=60, color=VERM, zorder=4, label="'best seed by validation' (old practice)")
        ax.set_xticks(K); ax.set_xlabel("ensemble size (seeds averaged)"); ax.set_ylabel(yl)
    axs[0].set_title("(a) total-energy error"); axs[1].set_title("(b) per-atom error")
    fig.suptitle("A6  Seed ensemble (accurate mode): 5 seeds beat a single model in 24 of 24 splits (R_tot −3.6 pp, MAE −6 %)")
    save(fig, "A6_ensemble", "Gain of averaging K seeds over the average single model, all 24 test splits.", axs[0], 3)
    copy("ensemble_study/ensemble_results.png", "A6_detail_ensemble_results", "Ensemble study overview")


# ============================== Part B (numbers from displacement/RESULTS.md) ==============================
def B1():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    before_after(axs[0], ["point defects", "planar faults"], [0.16, 0.29], [0.14, 0.18], "no force inputs", "+ initial GRACE forces", fmt="{:.2f}")
    axs[0].set_ylabel("test r_disp (lower = better)"); axs[0].set_title("(a) initial forces as inputs (phase-1 screen)")
    lab = ["c·F0 baseline", "CGCNN k3", "+ force proj.", "+ stable only", "+ norms/std", "PaiNN", "2-seed ens."]
    pt = [0.623, 0.257, 0.233, 0.202, 0.209, 0.191, 0.173]; pl = [0.715, 0.314, 0.219, 0.202, 0.171, 0.150, 0.142]
    axs[1].plot(range(len(lab)), pt, "-o", color=AFTER, lw=2, label="point (test)"); axs[1].plot(range(len(lab)), pl, "-s", color=ORANGE, lw=2, label="planar (test)")
    axs[1].set_xticks(range(len(lab))); axs[1].set_xticklabels(lab, rotation=30, ha="right", fontsize=8); axs[1].set_ylabel("test r_disp")
    axs[1].set_title("(b) the whole phase 1–5 progression (unseen compounds)")
    fig.suptitle("B1  What the graph needs: initial forces (biggest win), k3 shells, equivariance, norms, stable-only training")
    save(fig, "B1_graph_inputs", "Effect of the initial-force inputs and the cumulative phase 1–5 progression (from RESULTS.md).", axs, 4)
    copy("displacement/progression.png", "B1_detail_progression", "Displacement prediction: what each step buys")


def B2():
    fig, ax = plt.subplots(figsize=(9, 4.5))
    grouped(ax, ["point defects", "planar faults"], [[0.62, 0.72], [0.202, 0.202], [0.191, 0.150], [0.173, 0.142]],
            ["force × constant", "CGCNN + eqv. head", "PaiNN (equivariant)", "PaiNN 2-seed ensemble"], [BEFORE, "#9BB7D4", AFTER, "#003C64"])
    ax.set_ylabel("test r_disp (unseen compounds)"); ax.set_title("3 compound splits × 2 seeds")
    fig.suptitle("B2  Switch to PaiNN: equivariant vector features beat CGCNN, most clearly on planar faults")
    save(fig, "B2_painn", "CGCNN with equivariant head vs PaiNN (from RESULTS.md phases 3–5).", ax, 4)
    copy("displacement/final_models.png", "B2_detail_final_models", "PaiNN final models: parity, magnitude, error vs distance")


def B3():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    before_after(axs[0], ["validation", "test (unseen)"], [0.104, 0.185], [0.080, 0.158], "PaiNN, old recipe", "PaiNN + DefiNet recipe", fmt="{:.3f}")
    axs[0].set_ylabel("point r_disp"); axs[0].set_title("(a) PaiNN with L1, h512, lr 1e-4, EMA, AMSGrad")
    grouped(axs[1], ["point test r_disp"], [[0.295], [0.157], [0.150]], ["DefiNet as published", "+ our inputs (GRACE forces)", "+ k3 graph"], [BEFORE, "#9BB7D4", AFTER])
    axs[1].set_title("(b) our inputs also fix DefiNet (later a production member)")
    fig.suptitle("B3  DefiNet training recipe for PaiNN: point test r_disp 0.185 → 0.158")
    save(fig, "B3_recipe", "PaiNN old vs DefiNet recipe; DefiNet with our inputs (runs_ext, runs_ext2).", axs, 3)


def B4():
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    grouped(axs[0], ["point defects", "planar faults"], [[0.30, 0.28], [0.27, 0.29], [0.14, 0.14], [0.13, 0.12]],
            ["DefiNet (published)", "E3Relax (published)", "ours, single", "ours, ensemble"], [BEFORE, "#BBBBBB", AFTER, "#003C64"], fmt="{:.2f}")
    axs[0].set_ylabel("test r_disp on our data"); axs[0].set_title("(a) on our Laves data (unseen compounds)")
    ds = ["MP", "JARVIS", "vdW", "DefiNet low", "DefiNet high", "XMnO", "C2DB"]
    auth = [0.0565, 0.0407, 0.1164, 0.0017, 0.0390, 0.1039, 0.1683]; ours = [0.0518, 0.0405, 0.1125, 0.0017, 0.0420, 0.1350, 0.2306]
    rel = [100 * (o / a - 1) for o, a in zip(ours, auth)]
    axs[1].bar(range(len(ds)), rel, color=[AFTER if v <= 0.5 else VERM for v in rel])
    for i, v in enumerate(rel):
        axs[1].annotate(f"{v:+.0f} %", (i, v), ha="center", va="bottom" if v >= 0 else "top", fontsize=8, xytext=(0, 2 if v >= 0 else -2), textcoords="offset points")
    axs[1].axhline(0, color="#333333", lw=0.8); axs[1].set_xticks(range(len(ds))); axs[1].set_xticklabels(ds, fontsize=9)
    axs[1].set_ylabel("coordinate MAE vs authors' model (%)"); axs[1].set_title("(b) on their benchmarks (blue = better or tied; large relaxations lose)")
    fig.suptitle("B4  Against the published models: about 2× lower error on our data; best or tied on MP, JARVIS, vdW")
    save(fig, "B4_vs_published", "Ours vs DefiNet / E3Relax on our data and on their benchmarks (bench_data/bench_summary.json).", axs[0], 4)
    copy("displacement/plots/report/fig2_vs_definet_e3relax.png", "B4_detail_vs_definet_e3relax", "Report fig 2")


def B5():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    grouped(ax, ["point defects", "planar faults"], [[0.134, 0.150], [0.142, 0.148], [0.129, 0.125]],
            ["PaiNN, separate models", "PaiNN, one joint model", "joint ensemble PaiNN×2 + DefiNet×2"], [BEFORE, "#9BB7D4", AFTER])
    ax.set_ylabel("test r_disp (union compound split)"); ax.set_title("3 splits × 2 seeds")
    fig.suptitle("B5  One joint model for point + planar: matches separate models; the 4-member joint ensemble is best on planar")
    save(fig, "B5_joint_model", "Separate vs joint model and the joint ensemble that became production (runs_joint).", ax, 3)
    copy("displacement/plots/joint_vs_separate.png", "B5_detail_joint_vs_separate", "Joint vs separate")


def B6():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    before_after(axs[0], ["point", "planar"], [0.142, 0.148], [0.133, 0.142], "position-only", "+ energy head (λ = 0.3)")
    axs[0].set_ylabel("test r_disp"); axs[0].set_title("(a) energy as an auxiliary task improves positions (6/6, 5/6 runs)")
    before_after(axs[1], ["point ΔE"], [0.084], [0.066], "energy-only model", "multi-task head")
    axs[1].set_ylabel("ΔE median relative error"); axs[1].set_title("(b) and multi-task beats an energy-only model")
    fig.suptitle("B6  Energy as a second output: positions −0.009 (point) / −0.006 (planar), plus a relaxation energy")
    save(fig, "B6_multitask_energy", "Multi-task (positions + energy) vs single-task (runs_energy).", axs, 4)
    copy("displacement/plots/energy_multitask.png", "B6_detail_energy_multitask", "Energy multi-task study")


def B7():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    before_after(axs[0], ["mixed, all", "mixed, antisite region", "mixed, pure fault"], [0.392, 0.442, 0.172], [0.220, 0.237, 0.125], "zero-shot (point + planar data)", "mixed cells in training")
    axs[0].set_ylabel("test r_disp"); axs[0].set_title("(a) cells with an antisite inside a planar fault")
    before_after(axs[1], ["point", "planar"], [0.133, 0.142], [0.131, 0.138], "joint model (domain flag)", "unified, mixed-trained")
    axs[1].set_title("(b) no cost on the pure domains")
    fig.suptitle("B7  Unified model incl. mixed cells: mixed r_disp 0.39 → 0.22, no domain switch, no cost elsewhere")
    save(fig, "B7_unified_mixed", "Unified PaiNN zero-shot vs mixed-trained (runs_unified).", axs, 4)
    copy("displacement/plots/unified_mixed.png", "B7_detail_unified_mixed", "Unified model on mixed cells")


def B8():
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
    before_after(axs[0], ["point", "planar", "mixed"], [0.072, 0.115, 0.091], [0.060, 0.097, 0.071], "plain energy head", "harmonic estimate + learned residual")
    axs[0].set_ylabel("ΔE median relative error"); axs[0].set_title("(a) harmonic-residual energy (5–6 of 6 runs better)")
    r = J("displacement", "energy_compare", "results.json"); pre = "single model (3 splits × 2 seeds)"
    g = [[r[f"{pre}|{m}|{d}"][0] for d in ("point", "planar")] for m in ("CGCNN", "Graph Transformer", "unified PaiNN")]
    grouped(axs[1], ["point", "planar"], g, ["deployed CGCNN", "deployed Graph Transformer", "unified PaiNN"], [BEFORE, "#BBBBBB", AFTER])
    axs[1].set_ylabel("ΔE median relative error"); axs[1].set_title("(b) vs the deployed energy GNNs, same structures, unseen compounds")
    fig.suptitle("B8  Harmonic-residual energy: 2.5–3× better than the deployed energy models")
    save(fig, "B8_harmonic_energy", "Energy head with and without the harmonic term; PaiNN vs CGCNN / Transformer (energy_compare).", axs, 5)
    copy("displacement/plots/report/fig7_energy_vs_gnn.png", "B8_detail_energy_vs_gnn", "Report fig 7")
    copy("displacement/plots/report/fig1_unified_vs_separate.png", "B8_detail_unified_vs_separate", "Report fig 1: unified vs separate models")


def B9():
    copy("displacement/plots/report/fig6_data_generation.png", "B9_data_generator", "Our generator vs the team's LAMMPS labels: agreement and the saddle-point labels")


def B10():
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    lab = ["new antisites\n(gen_v1)", "team vacancies", "new vacancies", "new planar faults"]
    before_after(axs[0], lab, [0.453, 0.473, 0.518, 0.430], [0.171, 0.139, 0.166, 0.186], "without this data", "with this data in training", fmt="{:.2f}")
    axs[0].set_ylabel("test r_disp"); axs[0].set_title("(a) positions (6/6 runs better each)")
    before_after(axs[1], lab, [28.9, 50.4, 72.2, 31.9], [9.7, 7.9, 10.5, 10.9], "without this data", "with this data in training", fmt="{:.1f}")
    axs[1].set_ylabel("ΔE median relative error (%)"); axs[1].set_title("(b) relaxation energy")
    fig.suptitle("B10  Generated (and team vacancy) training data: new chemistry and new defect types go from unusable to ~0.17 r_disp / ~10 % ΔE")
    save(fig, "B10_generated_data", "Adding generated antisites, vacancies and planar faults (runs_gen, runs_full).", axs[0], 2)
    copy("displacement/plots/report/fig8_gen_data.png", "B10_detail_gen_data", "Report fig 8: generated antisites")
    copy("displacement/plots/report/fig10_data_types.png", "B10_detail_data_types", "Report fig 10: vacancies and generated planar faults")


def B11():
    v = ["unified ensemble\n(production before 28.11.)", "+ generated\nantisites (28.11.)", "+ vacancies,\ngen. planar (30.11.)"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for i, (nm, vals, c) in enumerate((("point", [0.065, 0.063, 0.068], AFTER), ("planar", [0.110, 0.089, 0.080], ORANGE), ("mixed", [0.157, 0.153, 0.135], GREEN))):
        axs[0].plot(range(3), vals, "-o", color=c, lw=2, label=nm)
    axs[0].set_xticks(range(3)); axs[0].set_xticklabels(v, fontsize=8); axs[0].set_ylabel("r_disp, team validation set"); axs[0].set_title("(a) positions on the team data"); axs[0].set_ylim(0, 0.18)
    for nm, vals, c in (("point", [3.2, 2.2, 2.3], AFTER), ("planar", [5.6, 6.8, 5.6], ORANGE), ("mixed", [4.9, 5.0, 3.3], GREEN)):
        axs[1].plot(range(3), vals, "-o", color=c, lw=2, label=nm)
    axs[1].set_xticks(range(3)); axs[1].set_xticklabels(v, fontsize=8); axs[1].set_ylabel("ΔE median rel. error (%)"); axs[1].set_title("(b) energy on the team data"); axs[1].set_ylim(0, 8)
    grouped(axs[2], ["new antisites", "vacancies", "new planar"], [[0.453, 0.518, 0.430], [0.171, 0.166, 0.186]], ["model without the data", "model with the data (now production)"], [BEFORE, AFTER], fmt="{:.2f}")
    axs[2].set_ylabel("r_disp, unseen compounds"); axs[2].set_title("(c) coverage of new chemistry / defect types")
    fig.suptitle("B11  Production retrains: team accuracy kept or improved while coverage grew to new chemistry and vacancies")
    save(fig, "B11_production", "Production ensemble versions on the shared team validation set; coverage from the paired split runs.", axs, 5)
    copy("displacement/plots/report/fig3_positions.png", "B11_detail_positions", "Report fig 3: production positions, held out")
    copy("displacement/plots/report/fig5_energy.png", "B11_detail_energy", "Report fig 5: production energy, held out")
    copy("displacement/plots/report/fig4_examples.png", "B11_detail_examples", "Report fig 4: example displacement fields")


def B12():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    before_after(axs[0], ["model right (r ≤ 0.3)", "model fails"], [100, 100], [80, 102], "GRACE from unrelaxed", "GRACE from prediction", fmt="{:.0f} %")
    axs[0].set_ylabel("total GRACE steps (relative)"); axs[0].set_title("(a) warm start: 20 % fewer steps when the model is right")
    grouped(axs[1], ["failures caught"], [[30], [64.5]], ["random 30 % of cells", "30 % with largest seed disagreement"], [BEFORE, AFTER], fmt="{:.0f} %")
    axs[1].set_ylabel("share of failures flagged (%)"); axs[1].set_title("(b) seed disagreement flags failures (AUC 0.86)")
    fig.suptitle("B12  Knowing when not to trust it: seed disagreement as a warning, GRACE warm start from the prediction")
    save(fig, "B12_trust", "Failure flag and hybrid warm start (failure/FINDINGS.md, failure/warm/REPORT.md).", axs, 4)
    copy("displacement/plots/failure/F7_detectability.png", "B12_detail_detectability", "Failure detectability")
    copy("displacement/plots/failure/F10_warm_start.png", "B12_detail_warm_start", "Warm start")


# ============================== Part C (data) ==============================
def C_data():
    T = J("displacement", "strain", "table.json"); H = J("displacement", "strain", "host_unstable.json")
    return T, H


def C1(T):
    S = np.arange(-10, 11)
    st = [r for r in T if not r["unstable"] and r["far_frac"] <= 0.5]
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    med = [np.median([abs(r["e_def_frozen"] - r["e_def"]) for r in st if r["s"] == s]) for s in S]
    p90 = [np.percentile([abs(r["e_def_frozen"] - r["e_def"]) for r in st if r["s"] == s], 90) for s in S]
    axs[0].plot(S, med, "-o", color=VERM, lw=2, label="median"); axs[0].plot(S, p90, "--", color=VERM, lw=1.5, label="90th percentile")
    axs[0].set_yscale("log"); axs[0].set_xlabel("strain (%)"); axs[0].set_ylabel("|E_def colleague − E_def relabelled| (eV)")
    axs[0].set_title("(a) error of the original labels (stable cells)")
    f = np.array([r["e_def_frozen"] for r in st]); t = np.array([r["e_def"] for r in st]); s = np.array([r["s"] for r in st])
    sc = axs[1].scatter(t, f, c=s, cmap="coolwarm", s=3, alpha=0.4, rasterized=True)
    lo, hi = np.percentile(np.r_[t, f], [0.2, 99.8]); axs[1].plot([lo, hi], [lo, hi], color="#333333", lw=1, ls="--")
    axs[1].set_xlim(lo, hi); axs[1].set_ylim(lo, hi); axs[1].set_xlabel("E_def, relabelled at fixed strain (eV)"); axs[1].set_ylabel("E_def, original data (eV)")
    plt.colorbar(sc, ax=axs[1], label="strain (%)"); axs[1].set_title("(b) original vs relabelled (stable cells; off-diagonal = wrong label)")
    axs[2].bar([0, 1], [1880, 39480], color=[BEFORE, AFTER])
    for i, v in enumerate([1880, 39480]):
        axs[2].annotate(f"{v:,}", (i, v), ha="center", va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
    axs[2].set_xticks([0, 1]); axs[2].set_xticklabels(["original:\nrelaxed (0 % only)", "now: relaxed at\nfixed strain"]); axs[2].set_ylabel("relaxed defect cells")
    axs[2].set_title("(c) usable relaxation labels")
    fig.suptitle("C1  Making the strain data usable: only 0 % was relaxed; strained cells were scaled and contained P·ΔV work → all 39,480 relabelled")
    save(fig, "C1_relabelling", "Original strain-scan labels vs our fixed-strain GRACE relabelling.", axs[0], 2)
    copy("displacement/plots/strain/S1_data.png", "C1_detail_data", "Strain data overview")


def C2(T, H):
    S = np.arange(-10, 11)
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    hs = [np.mean([v for k, v in H.items() if int(k.split("|")[1]) == s]) * 100 for s in S]
    re = [np.mean([r["unstable"] for r in T if r["s"] == s]) * 100 for s in S]
    axs[0].plot(S, hs, "-o", color=VERM, lw=2, label="pristine host lattice unstable")
    axs[0].plot(S, re, "-s", color=ORANGE, lw=2, label="defect cell rearranges (max |d| > 1 Å)")
    axs[0].set_xlabel("strain (%)"); axs[0].set_ylabel("share (%)"); axs[0].set_title("(a) the far-field effect: host instability grows with strain")
    st = [r for r in T if not r["unstable"]]
    ff = np.array([r["far_frac"] for r in st]) * 100
    axs[1].hist(ff, bins=np.linspace(0, 100, 51), color=AFTER)
    axs[1].axvline(np.median(ff), color="#333333", ls="--", lw=1); axs[1].annotate(f"median {np.median(ff):.1f} %", (np.median(ff), axs[1].get_ylim()[1] * 0.9), xytext=(5, 0), textcoords="offset points", fontsize=9)
    axs[1].axvline(50, color=VERM, lw=1); axs[1].annotate("collective\n(> 50 %)", (50, axs[1].get_ylim()[1] * 0.6), xytext=(5, 0), textcoords="offset points", fontsize=8, color=VERM)
    axs[1].set_yscale("log"); axs[1].set_xlabel("share of Σ|d|² beyond 8.9 Å (%)"); axs[1].set_ylabel("cells"); axs[1].set_title("(b) cells without rearrangement: mostly local, a collective tail")
    fl = J("displacement", "strain", "flag.json")
    grouped(axs[2], ["recall", "precision"], [[fl["host_flag"]["recall"] * 100, fl["host_flag"]["precision"] * 100],
                                             [fl["m7c"]["host_or_0.7"]["recall"] * 100, fl["m7c"]["host_or_0.7"]["precision_any"] * 100]],
            ["pristine host test", "host test + predicted max|d| > 0.7 Å"], [AFTER, GREEN], fmt="{:.0f} %")
    axs[2].set_ylabel("%"); axs[2].set_title("(c) flagging rearranging / collective cells (test)")
    fig.suptitle("C2  Far field verified: it is host-lattice instability (16 % → 74 % of hosts), cheaply flagged by a pristine rattle test")
    save(fig, "C2_far_field", "Host instability vs strain, far-field share of local cells, and the instability flag.", axs, 4)


def C3():
    def rows(n):
        R = []
        for k in range(3):
            R += J("displacement", "strain", "eval", f"{n}_sp{k}.json")["rows"]
        return [r for r in R if not r["unstable"]]
    Z, M = rows("zeroshot"), rows("m7c"); S = np.arange(-10, 11); TR = {-10, -6, -3, 0, 3, 6, 10}
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.8))
    for R, c, nm in ((Z, BEFORE, "current model (no strain data)"), (M, AFTER, "+ clean strain data")):
        axs[0].plot(S, [np.median([r["r"] for r in R if r["s"] == s]) for s in S], "-o", ms=4, lw=2, color=c, label=nm)
        axs[1].plot(S, [np.mean([abs(r["e_def_pred"] - r["e_def"]) for r in R if r["s"] == s]) for s in S], "-o", ms=4, lw=2, color=c)
    for a in axs[:2]:
        for s in TR:
            a.axvline(s, color="#E5E5E5", lw=6, zorder=0)
        a.set_xlabel("strain (%)  (grey: training strains)")
    axs[0].set_ylabel("median r_disp"); axs[0].set_title("(a) positions, unseen compounds")
    axs[1].set_ylabel("E_def MAE (eV)"); axs[1].set_yscale("log"); axs[1].set_title("(b) defect energy")
    cmp = J("displacement", "strain", "compare.json")["models"]
    before_after(axs[2], ["slope R²"], [cmp["zeroshot"]["slope_r2"]], [cmp["m7c"]["slope_r2"]], "current", "+ strain", fmt="{:.2f}")
    axs[2].set_title("(c) dE_def/dε per defect"); axs[2].set_ylim(0, 1.1)
    ks = ["point_r_disp", "planar_r_disp", "mixed_r_disp", "point_e_rel", "planar_e_rel"]
    before_after(axs[3], ["point r", "planar r", "mixed r", "point ΔE", "planar ΔE"], [cmp["zeroshot"]["team"][k][0] for k in ks], [cmp["m7c"]["team"][k][0] for k in ks], "current", "+ strain")
    axs[3].set_title("(d) original test sets: no regression")
    fig.suptitle("C3  Clean strain data in training: r_disp 0.58 → 0.185, E_def MAE 0.25 → 0.056 eV, slope R² 0.46 → 0.97")
    save(fig, "C3_strain_training", "Zero-shot vs clean-strain-trained model on unseen strain compounds and the original test sets.", axs[0], 2)
    copy("displacement/plots/strain/S2_models.png", "C3_detail_models", "Strain models incl. the all-cells variant and parity")


def C4():
    src = ["team point", "team planar", "mixed", "gen. antisites", "vacancies", "gen. planar", "strain (clean)"]
    n = [651, 1978, 1536, 1654, 1507, 5930, 8742]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    cols = [BEFORE, "#BBBBBB", "#DDDDDD", ORANGE, GREEN, PINK, AFTER]
    for row, use in ((1, n[:-1] + [0]), (0, n)):
        left = 0
        for v, c, s in zip(use, cols, src):
            if v:
                ax.barh(row, v, left=left, color=c, edgecolor="white", label=s if row == 0 else None)
                ax.annotate(f"{v:,}", (left + v / 2, row), ha="center", va="center", fontsize=8); left += v
        ax.annotate(f"{left:,} cells", (left, row), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["production 30.11.", "new production\n(training now)"]); ax.set_xlabel("training cells (incl. graphs later filtered as unstable)")
    ax.set_xlim(0, sum(n) * 1.12)
    fig.suptitle("C4  New production (2 PaiNN + 2 DefiNet) trains with the clean strain data; gain measured in C3, installation approved")
    save(fig, "C4_production_data", "Training-data composition of the current and the new production ensemble.", ax, 7)


def write_index():
    L = ["# Figures for UPDATES.md", "", "One or more figures per step. `make_figures.py` regenerates all of them (sources listed in its header).",
         "New figures exist as PNG and PDF; *detail* figures are copies of the existing study plots.", "", "| file | what it shows |", "|---|---|"]
    L += [f"| `{n}.png` | {c} |" for n, c in INDEX]
    open(os.path.join(OUT, "README.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (A1, A2, A3, A4, A5, A6, B1, B2, B3, B4, B5, B6, B7, B8, B9, B10, B11, B12):
        f()
    T, H = C_data(); C1(T); C2(T, H); C3(); C4()
    write_index()
