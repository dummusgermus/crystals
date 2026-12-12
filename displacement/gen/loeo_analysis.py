"""Leave-one-element-out (runs_loeo, train_disp.py --holdout-element X) vs the same structures predicted by a model
that saw element X in other compounds (runs_gen: random compound splits, structure's compound in test).

    python displacement/gen/loeo_analysis.py   -> gen_data/loeo.{md,json}, plots/report/fig9_loeo.{png,pdf}

Matched sets per element X: structures in the LOEO test set (every compound with X) that also have a reference
prediction with the compound unseen but X seen:
  team compounds  runs_gen test items (seed 0; the first union split that has the compound in test)
  gen compounds   the 119 held-out generated compounds (gen_data/gentest/new_*_s0_sp0.pt, runs_gen seed 0 split 0)
Per structure: r = ||d_pred - d_true|| / ||d_true|| over the loss atoms (point: within 8.9 A), stable, moving;
energy: |E_pred - E_true| / |E_true| (|E_true| > 1 meV) with the view-sum labels of the items (gen reference:
same, computed from the superset graph). Medians per domain; both sides single models (seed 0).
"""
import glob
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
PRE = "joint_painn_rt8.9_buf4_k3_hk3_base+cyc+force_st1_eqvF_l1_norm_std_ema_nodf_ew0.3_uni_mx_eh_dfrecipe_genv1"
DOM = {0: "point", 1: "planar", 2: "mixed"}


def item_scores(it):
    m = it["mask"]; p, y = it["pred"][m], it["y"][m]
    r = float((p - y).norm() / y.norm().clamp(min=1e-12))
    et = float(it["e_true"].sum()); ep = float(it["e_pred"].sum())
    return r, (abs(ep - et) / abs(et) if abs(et) > 1e-3 else None)


def ok(it):
    return not it["unstable"] and not it["null"]


def reference():
    ref = {}
    for k in range(3):
        for it in torch.load(os.path.join(DISP, "runs_gen", "preds", f"{PRE}_s0_sp{k}.pt"), weights_only=False, map_location="cpu")["test"]:
            key = (it["folder"], it["key"], it["dom"])
            if ok(it) and key not in ref:
                ref[key] = item_scores(it)
    # held-out generated compounds (point): predict_disp output + superset graphs
    G = torch.load(os.path.join(DISP, "data", "superset_point_gen_v1_test.pt"), weights_only=False)
    P = torch.load(os.path.join(DISP, "gen_data", "gentest", f"new_{PRE}_s0_sp0.pt"), weights_only=False)
    for g, p in zip(G, P):
        a, b = g.defect_key.split("-")[1:3]
        if g.unstable or a == b:
            continue
        ids = p["node_ids"]; m = g.dist[ids] <= 8.9 + 1e-6
        y = g.disp[ids][m]; d = p["disp"][m]
        et = float((g.pe1 - g.pe0)[ids].sum())  # view-sum label, as the items
        ref[(g.folder, g.defect_key, 0)] = (float((d - y).norm() / y.norm().clamp(min=1e-12)),
                                            abs(p["e_relax"] - et) / abs(et) if abs(et) > 1e-3 else None)
    return ref


def main():
    ref = reference()
    rows, res = [], {}
    for f in sorted(glob.glob(os.path.join(DISP, "runs_loeo", "preds", f"{PRE}_loeo*_s0_sp0.pt"))):
        el = os.path.basename(f).split("_loeo")[1].split("_")[0]
        items = [it for it in torch.load(f, weights_only=False, map_location="cpu")["test"] if ok(it)]
        res[el] = {}
        for dom in (0, 1, 2):
            pairs = [(item_scores(it), ref[(it["folder"], it["key"], dom)]) for it in items
                     if it["dom"] == dom and (it["folder"], it["key"], dom) in ref]
            n_all = sum(it["dom"] == dom for it in items)
            if not pairs:
                continue
            rl = np.array([p[0][0] for p in pairs]); rr = np.array([p[1][0] for p in pairs])
            ee = [(p[0][1], p[1][1]) for p in pairs if p[0][1] is not None and p[1][1] is not None]
            el_ = np.array([e[0] for e in ee]); er_ = np.array([e[1] for e in ee])
            res[el][DOM[dom]] = dict(n=len(pairs), n_test=n_all, r_seen=float(np.median(rr)), r_loeo=float(np.median(rl)),
                                     e_seen=float(np.median(er_)), e_loeo=float(np.median(el_)))
            rows.append((el, DOM[dom], res[el][DOM[dom]]))
    L = ["# Leave-one-element-out: is an unseen element harder than an unseen compound?", "",
         "Same structures, two models (seed 0): **element seen** = random compound split (runs_gen; the compound is unseen, "
         "element X occurs in other training compounds); **element unseen** = every compound with X held out (runs_loeo). "
         "Training data: team + generated point data (antisites). Medians over stable, moving structures.", "",
         "| element | domain | n | r_disp, X seen | r_disp, X unseen | ratio | ΔE rel., X seen | ΔE rel., X unseen |",
         "|---|---|---|---|---|---|---|---|"]
    for el, dom, x in rows:
        L.append(f"| {el} | {dom} | {x['n']} | {x['r_seen']:.3f} | {x['r_loeo']:.3f} | {x['r_loeo'] / x['r_seen']:.1f}× | "
                 f"{100 * x['e_seen']:.1f}% | {100 * x['e_loeo']:.1f}% |")
    for dom in ("point", "planar", "mixed"):
        xs = [x for _, d, x in rows if d == dom]
        if xs:
            L.append(f"| **median of elements** | {dom} | {sum(x['n'] for x in xs)} | {np.median([x['r_seen'] for x in xs]):.3f} | "
                     f"{np.median([x['r_loeo'] for x in xs]):.3f} | {np.median([x['r_loeo'] / x['r_seen'] for x in xs]):.1f}× | "
                     f"{100 * np.median([x['e_seen'] for x in xs]):.1f}% | {100 * np.median([x['e_loeo'] for x in xs]):.1f}% |")
    open(os.path.join(DISP, "gen_data", "loeo.md"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(DISP, "gen_data", "loeo.json"), "w"), indent=1)
    print("\n".join(L))
    plot(rows)


def plot(rows):
    os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, dom in zip(axs, ("point", "planar", "mixed")):
        R = [(el, x) for el, d, x in rows if d == dom]
        xs = np.arange(len(R)); w = 0.38
        for j, (lab, col, k) in enumerate((("element seen (compound unseen)", "#56B4E9", "r_seen"),
                                           ("element unseen", "#D55E00", "r_loeo"))):
            b = ax.bar(xs + (j - 0.5) * w, [x[k] for _, x in R], w * 0.92, color=col, label=lab)
            ax.bar_label(b, fmt="%.2f", padding=2, fontsize=7)
        ax.set_xticks(xs); ax.set_xticklabels([el for el, _ in R]); ax.set_title(dom, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("r_disp (median, lower is better)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Leave-one-element-out: same structures, element seen vs unseen in training", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = os.path.join(DISP, "plots", "report", "fig9_loeo")
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    print("saved", out + ".png")


if __name__ == "__main__":
    main()
