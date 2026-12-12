"""More data types in training: team + generated antisites (runs_gen, base) vs + vacancies (team + generated) vs
+ vacancies + generated planar faults (runs_full). Production recipe, 3 union splits x 2 seeds, paired.

    bash displacement/gen/eval_full.sh            (GPU: predictions of every checkpoint on the evaluation files)
    python displacement/gen/compare_full.py       -> gen_data/compare_full.{md,json}, plots/report/fig10_data_types.{png,pdf}

Evaluation sets (stable, moving structures; point r within 8.9 A, planar all atoms; ΔE vs the cell totals):
  team antisites / planar / mixed   train_disp test items (identical test compounds in every variant)
  team vacancies                    data/superset_point_vac.pt, compounds in the split's test part
  new compounds: antisites / vacancies / planar   the 119 held-out generated compounds
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
sys.path.insert(0, DISP); sys.path.insert(0, os.path.dirname(DISP))
PRE = "joint_painn_rt8.9_buf4_k3_hk3_base+cyc+force_st1_eqvF_l1_norm_std_ema_nodf_ew0.3_uni_mx_eh_dfrecipe_genv1"
VAR = {"base": ("runs_gen", ""), "+vac": ("runs_full", "_vac"), "+vac +planar": ("runs_full", "_vac_pl")}
RUNS = [(s, k) for k in range(3) for s in (0, 1)]
EV = os.path.join(DISP, "gen_data", "evalfull")
SETS = {"team_vac": "superset_point_vac.pt", "gen_antisite": "superset_point_gen_v1_test.pt",
        "gen_vac": "superset_point_gen_v1_vac_test.pt", "gen_planar": "superset_planar_gen_v1_test.pt"}


def test_compounds(sp):
    import train_disp as T
    keys = sorted(T.union_keys()); rng = np.random.default_rng(1000 + sp); rng.shuffle(keys)
    n1 = int(round(0.7 * len(keys))); n2 = n1 + int(round(0.15 * len(keys)))
    return set(keys[n2:])


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


def from_items(var, s, k):
    d, tag = VAR[var]
    items = torch.load(os.path.join(DISP, d, "preds", f"{PRE}{tag}_s{s}_sp{k}.pt"), weights_only=False, map_location="cpu")["test"]
    out = {}
    for name, sel in (("team antisites", lambda it: it["dom"] == 0 and "--1-" not in it["key"]),
                      ("team planar", lambda it: it["dom"] == 1), ("team mixed", lambda it: it["dom"] == 2)):
        r, e = [], []
        for it in items:
            if not sel(it) or it["unstable"] or it["null"]:
                continue
            m = it["mask"]; r.append(float((it["pred"][m] - it["y"][m]).norm() / it["y"][m].norm().clamp(min=1e-12)))
            et = float(it["e_true"].sum())
            if abs(et) > 1e-3:
                e.append(abs(float(it["e_pred"].sum()) - et) / abs(et))
        out[name] = (med(r), med(e))
    return out


def from_preds(G, P, keep):
    r, e = [], []
    for g, p in zip(G, P):
        if not keep(g) or g.unstable:
            continue
        ids = p["node_ids"]
        m = (g.dist[ids] <= 8.9 + 1e-6) if g.domain == "point" else torch.ones(len(ids), dtype=torch.bool)
        y = g.disp[ids][m]; d = p["disp"][m]
        if float(y.norm(dim=-1).max()) < 1e-4:
            continue  # null structure
        r.append(float((d - y).norm() / y.norm().clamp(min=1e-12)))
        et = float((g.pe1 - g.pe0)[ids].sum())
        if abs(et) > 1e-3:
            e.append(abs(p["e_relax"] - et) / abs(et))
    return med(r), med(e)


def main():
    G = {n: torch.load(os.path.join(DISP, "data", f), weights_only=False) for n, f in SETS.items()}
    tc = {k: test_compounds(k) for k in range(3)}
    res = {v: [] for v in VAR}
    for v, (d, tag) in VAR.items():
        for s, k in RUNS:
            row = from_items(v, s, k)
            for n in SETS:
                P = torch.load(os.path.join(EV, f"{n}_{PRE}{tag}_s{s}_sp{k}.pt"), weights_only=False)
                keep = (lambda g, k=k: g.folder[4:] in tc[k]) if n == "team_vac" else (lambda g: True)
                row[{"team_vac": "team vacancies", "gen_antisite": "new compounds: antisites",
                     "gen_vac": "new compounds: vacancies", "gen_planar": "new compounds: planar"}[n]] = from_preds(G[n], P, keep)
            res[v].append(row)
    names = ["team antisites", "team vacancies", "team planar", "team mixed",
             "new compounds: antisites", "new compounds: vacancies", "new compounds: planar"]
    L = ["# Vacancies and generated planar faults in training", "",
         "Paired over 3 union splits × 2 seeds (production recipe). **base** = team data + generated antisites (runs_gen); "
         "**+vac** = + team and generated vacancy cells; **+vac +planar** = + generated planar faults (the 10 team stacking "
         "sequences per new compound). New compounds = the 119 held-out generated compounds.", "",
         "| set | metric | base | +vac | +vac +planar | +vac − base | +planar − +vac |", "|---|---|---|---|---|---|---|"]
    out = {}
    for n in names:
        for j, met in enumerate(("r_disp", "ΔE rel.")):
            a = {v: np.array([row[n][j] for row in res[v]]) for v in VAR}
            d1 = a["+vac"] - a["base"]; d2 = a["+vac +planar"] - a["+vac"]
            f = (lambda x: f"{100 * x:.1f}%") if j else (lambda x: f"{x:.3f}")
            L.append(f"| {n} | {met} | {f(a['base'].mean())} | {f(a['+vac'].mean())} | {f(a['+vac +planar'].mean())} | "
                     f"{f(d1.mean())} ({int((d1 < 0).sum())}/6) | {f(d2.mean())} ({int((d2 < 0).sum())}/6) |")
            out[f"{n}|{met}"] = {v: a[v].tolist() for v in VAR}
    open(os.path.join(DISP, "gen_data", "compare_full.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(DISP, "gen_data", "compare_full.json"), "w"), indent=1)
    print("\n".join(L))
    plot(out, names)


def plot(out, names):
    os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    col = {"base": "#E69F00", "+vac": "#56B4E9", "+vac +planar": "#009E73"}
    lab = {"base": "team + gen antisites", "+vac": "+ vacancies", "+vac +planar": "+ vacancies + gen planar"}
    for ax, met in zip(axs, ("r_disp", "ΔE rel.")):
        xs = np.arange(len(names)); w = 0.27
        for j, v in enumerate(col):
            vals = [np.mean(out[f"{n}|{met}"][v]) for n in names]; err = [np.std(out[f"{n}|{met}"][v]) for n in names]
            ax.bar(xs + (j - 1) * w, vals, w * 0.92, yerr=err, capsize=2, color=col[v], label=lab[v])
        ax.set_xticks(xs); ax.set_xticklabels([n.replace("new compounds: ", "new: ").replace("team ", "team\n").replace("new: ", "new\n")
                                               for n in names], fontsize=8)
        ax.set_ylabel(met + " (lower is better)"); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Adding vacancy cells and generated planar faults (3 splits × 2 seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    o = os.path.join(DISP, "plots", "report", "fig10_data_types")
    for ext in ("png", "pdf"):
        fig.savefig(f"{o}.{ext}", dpi=200)
    print("saved", o + ".png")


if __name__ == "__main__":
    main()
