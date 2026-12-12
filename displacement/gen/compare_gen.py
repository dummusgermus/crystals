"""Team-only (runs_unified) vs team + generated point data (runs_gen, --point-extra gen_v1_train), production recipe,
3 union splits x 2 seeds, paired by (seed, split).

    python displacement/gen/compare_gen.py   -> gen_data/compare_gen.{md,json}, plots/report/fig8_gen_data.{png,pdf}

(a) team test compounds: train_disp test metrics (identical test sets; point energy = view-sum labels, as runs_unified)
(b) 119 held-out generated compounds (gen_data/gentest/<base|new>_<run key>.pt from gen/score_models.sh, and the
    production ensemble prod.pt): stable antisite cells, r_disp within 8.9 A, ΔE vs full-cell totals (gen/score_gen.py).
"""
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
PRE = "joint_painn_rt8.9_buf4_k3_hk3_base+cyc+force_st1_eqvF_l1_norm_std_ema_nodf_ew0.3_uni_mx_eh_dfrecipe"
RUNS = [(s, k) for k in range(3) for s in (0, 1)]
TEAM_KEYS = ["point_r_disp", "planar_r_disp", "mixed_r_disp", "point_e_rel", "planar_e_rel", "mixed_e_rel"]
GT = torch.load(os.path.join(DISP, "data", "superset_point_gen_v1_test.pt"), weights_only=False)


def team(variant, s, k):
    d, tag = ("runs_unified", "") if variant == "base" else ("runs_gen", "_genv1")
    return json.load(open(os.path.join(DISP, d, "results", f"{PRE}{tag}_s{s}_sp{k}.json")))["test"]


def gen_scores(pred_file):
    P = torch.load(pred_file, weights_only=False)
    r, e, t = [], [], []
    for g, p in zip(GT, P):
        assert g.folder == p["folder"]
        a, b = g.defect_key.split("-")[1:3]
        if g.unstable or a == b:
            continue
        ids = p["node_ids"]; m = g.dist[ids] <= 8.9 + 1e-6; y = g.disp[ids][m]; d = p["disp"][m]
        r.append(float((d - y).norm() / y.norm().clamp(min=1e-12))); e.append(p["e_relax"]); t.append(float(g.dE_total))
    e, t = np.array(e), np.array(t); big = np.abs(t) > 1e-3
    return dict(r_disp=float(np.median(r)), e_rel=float(np.median(np.abs(e - t)[big] / np.abs(t[big]))), n=len(r))


def main():
    res = {"team": {}, "gen": {}}
    for v in ("base", "new"):
        res["team"][v] = [team(v, s, k) for s, k in RUNS]
        tag = "" if v == "base" else "_genv1"
        res["gen"][v] = [gen_scores(os.path.join(DISP, "gen_data", "gentest", f"{v}_{PRE}{tag}_s{s}_sp{k}.pt")) for s, k in RUNS]
    prod = gen_scores(os.path.join(DISP, "gen_data", "gentest", "prod.pt"))
    L = ["# Generated point data (gen_v1) in training: team-only vs team + gen", "",
         "Production recipe (unified PaiNN, mixed-trained, λ 0.3 + harmonic residual), 3 union splits × 2 seeds, paired. "
         "Team test sets identical; gen = 80% of the 593 generated compounds in training, 119 held out.", "",
         "| metric | team-only | team + gen | paired diff (new − base) | runs better |", "|---|---|---|---|---|"]
    rows = []
    for k in TEAM_KEYS:
        b = np.array([x[k] for x in res["team"]["base"]]); n = np.array([x[k] for x in res["team"]["new"]])
        rows.append((f"team test: {k}", b, n))
    for k in ("r_disp", "e_rel"):
        b = np.array([x[k] for x in res["gen"]["base"]]); n = np.array([x[k] for x in res["gen"]["new"]])
        rows.append((f"held-out gen compounds: point {k}", b, n))
    for name, b, n in rows:
        d = n - b
        L.append(f"| {name} | {b.mean():.3f} ± {b.std():.3f} | {n.mean():.3f} ± {n.std():.3f} | "
                 f"{d.mean():+.3f} ± {d.std():.3f} | {int((d < 0).sum())}/6 |")
    L += ["", f"Production ensemble (team-only, 4 members) on the same held-out gen compounds: r_disp {prod['r_disp']:.3f}, "
          f"ΔE {100 * prod['e_rel']:.1f}% (n {prod['n']} stable antisite cells)."]
    open(os.path.join(DISP, "gen_data", "compare_gen.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(res, prod=prod), open(os.path.join(DISP, "gen_data", "compare_gen.json"), "w"), indent=1)
    print("\n".join(L))
    plot(rows)


def plot(rows):
    os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sel = {"team test: point_r_disp": "team test\npoint r_disp", "team test: point_e_rel": "team test\npoint ΔE rel.",
           "team test: mixed_r_disp": "team test\nmixed r_disp", "team test: planar_r_disp": "team test\nplanar r_disp",
           "held-out gen compounds: point r_disp": "new compounds\npoint r_disp",
           "held-out gen compounds: point e_rel": "new compounds\npoint ΔE rel."}
    R = [(sel[n], b, x) for n, b, x in rows if n in sel]
    fig, ax = plt.subplots(figsize=(9, 3.9)); w = 0.38
    for j, (lab, col, idx) in enumerate((("team data only", "#E69F00", 1), ("team + generated data", "#009E73", 2))):
        v = [r[idx].mean() for r in R]; e = [r[idx].std() for r in R]
        b = ax.bar(np.arange(len(R)) + (j - 0.5) * w, v, w * 0.92, yerr=e, capsize=3, color=col, label=lab)
        ax.bar_label(b, fmt="%.3f", padding=2, fontsize=7)
    ax.set_xticks(range(len(R))); ax.set_xticklabels([r[0] for r in R], fontsize=8)
    ax.set_ylabel("error (lower is better)"); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Unified PaiNN with generated point-defect data (3 splits × 2 seeds)", fontsize=10)
    fig.legend(loc="lower center", ncol=2, frameon=False); fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = os.path.join(DISP, "plots", "report", "fig8_gen_data")
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    print("saved", out + ".png")


if __name__ == "__main__":
    main()
