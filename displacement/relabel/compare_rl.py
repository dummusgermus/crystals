"""Relabel, stage 5 (.venv): current recipe trained on the old labels (runs_full ..._vac_pl) vs the same recipe trained
on the corrected planar labels (runs_rl ..._vac_pl_rl), each scored against BOTH label sets. Seed 0, union splits 0-2.
    python displacement/relabel/compare_rl.py -> relabel/compare_rl.{md,json}, plots/failure/F13_relabel_retrain.{png,pdf}
Sets: team test planar (train_disp test items), new-compound planar (119 held-out compounds, failure/evallarge),
plus team point / mixed and new antisite / vacancy (labels unchanged; checks that nothing else got worse).
Scored: stable cells under the label set used (relabelling can make a cell unstable), r_disp, fail = r > 0.3,
relative relaxation-energy error. 'changed' = only the relabelled cells.
"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
MOD = {"old": ("runs_full", "dfrecipe_genv1_vac_pl_s0"), "rl": ("runs_rl", "dfrecipe_genv1_vac_pl_rl_s0")}
MLAB = {"old": "trained on old labels", "rl": "trained on corrected labels"}
DOM = {0: "point", 1: "planar", 2: "mixed"}


def ckpt(m, k):
    d, pat = MOD[m]
    f = glob.glob(os.path.join(DISP, d, "preds", f"*{pat}_sp{k}.pt")); assert len(f) == 1, (m, k, f)
    return f[0]


def score(y, p, et, ep):
    yn = float(y.norm())
    return dict(r=float((p - y).norm() / yn), e=abs(ep - et) / abs(et) if abs(et) > 1e-3 else np.nan)


def main():
    lab = {}
    for L, d in (("old", "data"), ("new", "data_rl")):
        lab[L] = {g.folder: g for f in ("superset_planar.pt", "superset_planar_gen_v1_test.pt")
                  for g in torch.load(os.path.join(DISP, d, f), weights_only=False)}
    changed = {k for k, g in lab["new"].items() if getattr(g, "relabelled", False)}
    rows = []  # model, labels, split, set, dom, changed, r, e
    for m in MOD:
        for k in range(3):
            P = torch.load(ckpt(m, k), weights_only=False, map_location="cpu")
            key = os.path.basename(ckpt(m, k))[:-3]
            for it in P["test"]:
                if it["null"]:
                    continue
                dom = DOM[it["dom"]]
                for L in ("old", "new"):
                    if dom == "planar":
                        g = lab[L][it["folder"]]
                        if g.unstable or float(g.disp.norm(dim=-1).max()) < 1e-4:
                            continue
                        rows.append(dict(model=m, labels=L, split=k, set="team", dom=dom, changed=it["folder"] in changed,
                                         **score(g.disp, it["pred"], float((g.pe1 - g.pe0).sum()), float(it["e_pred"].sum()))))
                    elif not it["unstable"]:
                        mk = it["mask"].bool()
                        rows.append(dict(model=m, labels=L, split=k, set="team", dom=dom, changed=False,
                                         **score(it["y"][mk], it["pred"][mk], float(it["e_true"].sum()), float(it["e_pred"].sum()))))
            for n, f in (("gen_antisite", "superset_point_gen_v1_test.pt"), ("gen_vac", "superset_point_gen_v1_vac_test.pt"),
                         ("gen_planar", "superset_planar_gen_v1_test.pt")):
                pf = os.path.join(DISP, "failure", "evallarge", f"{n}_{key}.pt")
                Pn = torch.load(pf, weights_only=False)
                for L in ("old", "new"):
                    G = [lab[L][p["folder"]] for p in Pn] if n == "gen_planar" else \
                        torch.load(os.path.join(DISP, "data", f), weights_only=False)
                    for g, p in zip(G, Pn):
                        if g.unstable:
                            continue
                        ids = p["node_ids"]; y = g.disp[ids]
                        msk = (g.dist[ids] <= 8.9 + 1e-6) if g.domain == "point" else torch.ones(len(ids), dtype=torch.bool)
                        if float(y[msk].norm(dim=-1).max()) < 1e-4:
                            continue
                        rows.append(dict(model=m, labels=L, split=k, set="new", dom=n.split("_")[1].replace("antisite", "point"),
                                         changed=g.folder in changed,
                                         **score(y[msk], p["disp"][msk], float((g.pe1 - g.pe0)[ids].sum()), float(p["e_relax"]))))
    json.dump(rows, open(os.path.join(HERE, "compare_rl.json"), "w"))
    SETS = [("team", "point", False), ("team", "planar", False), ("team", "planar", True), ("team", "mixed", False),
            ("new", "point", False), ("new", "vac", False), ("new", "planar", False), ("new", "planar", True)]
    out = ["# Retrain on the corrected planar labels", "",
           "Median r_disp / fail rate (r > 0.3) / median relative ΔE, stable cells, mean of 3 splits (paired: splits where "
           "the corrected-label model is better). 'only changed' = relabelled cells only.", ""]
    stats = {}
    for L in ("old", "new"):
        out += [f"## scored against the {'old' if L == 'old' else 'corrected'} labels", "",
                "| set | n | " + " | ".join(f"{MLAB[m]}: r / fail / ΔE" for m in MOD) + " | rl better (r) |", "|---|---|---|---|---|"]
        for s, d, ch in SETS:
            cell = {}
            for m in MOD:
                per = []
                for k in range(3):
                    sel = [r for r in rows if r["model"] == m and r["labels"] == L and r["split"] == k and r["set"] == s
                           and r["dom"] == d and (r["changed"] or not ch)]
                    if sel:
                        per.append((np.median([r["r"] for r in sel]), np.mean([r["r"] > 0.3 for r in sel]),
                                    np.nanmedian([r["e"] for r in sel]), len(sel)))
                cell[m] = np.array(per)
            if any(len(v) == 0 for v in cell.values()):
                continue
            stats[f"{L}|{s}|{d}|{int(ch)}"] = {m: cell[m].tolist() for m in MOD}
            better = int(np.sum(cell["rl"][:, 0] < cell["old"][:, 0]))
            out.append(f"| {s} {d}{' (only changed)' if ch else ''} | {int(cell['old'][:, 3].mean())} | " +
                       " | ".join(f"{cell[m][:, 0].mean():.3f} / {cell[m][:, 1].mean():.0%} / {100 * cell[m][:, 2].mean():.1f}%" for m in MOD) +
                       f" | {better}/3 |")
        out.append("")
    open(os.path.join(HERE, "compare_rl.md"), "w").write("\n".join(out) + "\n")
    json.dump(stats, open(os.path.join(HERE, "compare_rl_stats.json"), "w"), indent=1)
    print("\n".join(out))
    plot(stats)


def plot(stats):
    os.environ.setdefault("MPLCONFIGDIR", "/var/tmp/claude-2864/-work-log1-erik-mueller-code/33abe557-bd5a-401e-b4d0-c6af7d6bb3b3/scratchpad/mpl")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C = {"old": "#999999", "rl": "#0072B2"}
    fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, L in zip(axs, ("old", "new")):
        keys = [k for k in stats if k.startswith(L + "|")]
        x = np.arange(len(keys))
        for j, m in enumerate(MOD):
            v = np.array([np.array(stats[k][m])[:, 0] for k in keys])
            ax.bar(x + (j - 0.5) * 0.38, v.mean(1), 0.36, color=C[m], label=MLAB[m])
            ax.errorbar(x + (j - 0.5) * 0.38, v.mean(1), yerr=[v.mean(1) - v.min(1), v.max(1) - v.mean(1)], fmt="none", ecolor="#333333", lw=0.8, capsize=2)
        ax.set_xticks(x); ax.set_xticklabels([" ".join(k.split("|")[1:3]) + ("\n(changed)" if k.endswith("|1") else "") for k in keys], fontsize=8, rotation=20)
        ax.set_title(f"scored against the {'old' if L == 'old' else 'corrected'} labels", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("median r_disp (lower = better)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Retrain on corrected planar labels (bars = mean of 3 splits, whiskers = range)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DISP, "plots", "failure", f"F13_relabel_retrain.{ext}"), dpi=200)
    print("saved F13")


if __name__ == "__main__":
    sys.exit(main())
