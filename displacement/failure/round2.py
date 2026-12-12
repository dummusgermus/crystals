"""Large relaxations, round 2: pick the best position loss of round 1 (compare_large.json) and write the next tasks.

Score per variant = mean over {team test, new compounds} x {point, planar, mixed} of the failure rate of stable
cells with max|d| >= 0.2 A (mean over the 3 splits). A loss counts as better only if it lowers that score by
>= 2 percentage points AND does not raise the overall median r_disp by more than 5% (relative).

Round 2 = the best loss + architecture changes aimed at the under-fit of large displacements:
  gate    output d = Linear(v) * exp(g(s)): per-atom invariant magnitude gate      (--d-gate)
  gatenv  gate + no per-atom vector RMS norm (the norm fixes each atom's vector size)  (--d-gate --no-vnorm)
  wm2     stronger magnitude weighting (if the best loss uses it)                   (--w-mag 2)
  wd      weight decay 1e-3 instead of 1e-5 (if not): round 1 showed MSE fits large relaxations on training
          compounds (planar 0.5-1 A: 60% -> 7% fail) without any gain on unseen ones -> a generalisation gap  (--wd 1e-3)

    python displacement/failure/round2.py -> displacement/tasks_large2.txt, failure/round2_variants.json, failure/round2_choice.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE)
FLAGS = {"base": "", "wm1": " --w-mag 1", "mse": " --loss mse", "msewm1": " --loss mse --w-mag 1"}
LAB = {"base": "L1", "wm1": "L1 + magnitude weight", "mse": "MSE", "msewm1": "MSE + magnitude weight"}
PAT = {"base": ("runs_full", "dfrecipe_genv1_vac_pl_s0"), "wm1": ("runs_large", "vac_pl_wm1_s0"),
       "mse": ("runs_large", "vac_pl_mse_s0"), "msewm1": ("runs_large", "vac_pl_msewm1_s0")}


def tag(stem, name):
    return stem.replace("wm1", "wm2") if name == "wm2" else f"{stem}_{name}"


def main():
    S = json.load(open(os.path.join(HERE, "compare_large.json")))
    score, rmed = {}, {}
    for v in FLAGS:
        f = [np.nanmean(S[k][v]) for k in S if "fail rate" in k and not np.all(np.isnan(S[k]["base"]))]
        r = [np.nanmean(S[k][v]) for k in S if "median r_disp" in k]
        score[v], rmed[v] = float(np.nanmean(f)), float(np.nanmean(r))
    ok = [v for v in FLAGS if v != "base" and score[v] <= score["base"] - 0.02 and rmed[v] <= 1.05 * rmed["base"]]
    best = min(ok, key=lambda v: score[v]) if ok else "base"
    print("score (large fail rate):", {k: round(x, 3) for k, x in score.items()})
    print("median r_disp:", {k: round(x, 3) for k, x in rmed.items()}, "-> best", best)
    third = ("wm2", " --w-mag 2", "stronger magnitude weight (x^2)") if "wm" in best else ("wd", " --wd 1e-3", "weight decay 1e-3")
    arch = [("gate", " --d-gate", "magnitude gate"), ("gatenv", " --d-gate --no-vnorm", "gate, no vector norm"), third]
    src = open(os.path.join(DISP, "tasks_large.txt")).read().splitlines()[:3]  # wm1, splits 0-2
    lines = []
    stem = "vac_pl" + ("" if best == "base" else f"_{best}")
    for name, fl, _ in arch:
        for ln in src:
            ln = ln.replace(" --w-mag 1", "").replace("--group disp-large", "--group disp-large2")
            flags = FLAGS[best] + fl
            if name == "wm2":
                flags = flags.replace(" --w-mag 1", "")
            ln = ln.replace("--tag dfrecipe_genv1_vac_pl_wm1", f"--tag dfrecipe_genv1_{tag(stem, name)}") + flags
            lines.append(ln)
    open(os.path.join(DISP, "tasks_large2.txt"), "w").write("\n".join(lines) + "\n")
    var = {"base": list(PAT["base"])}; lab = {"base": "L1 (current)"}
    if best != "base":
        var[best] = list(PAT[best]); lab[best] = LAB[best] + " (round 1 best)"
    for name, _, d in arch:
        var[name] = ["runs_large", f"{tag(stem, name)}_s0"]
        lab[name] = LAB[best].replace("magnitude weight", "magnitude weight squared (alpha 2)") if name == "wm2" else f"{LAB[best]} + {d}"
    json.dump(dict(variants=var, labels=lab, title="Large relaxations, round 2: architecture"),
              open(os.path.join(HERE, "round2_variants.json"), "w"), indent=1)
    json.dump(dict(score=score, median_r=rmed, best=best, arch=[a[0] for a in arch]),
              open(os.path.join(HERE, "round2_choice.json"), "w"), indent=1)
    print(f"{len(lines)} tasks -> tasks_large2.txt; variants:", list(var))


if __name__ == "__main__":
    main()
