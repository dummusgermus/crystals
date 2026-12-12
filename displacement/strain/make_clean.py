"""Clean strain training files (.venv): drop cells whose strained HOST lattice is unstable (pristine_stability.py:
rattled pristine drops > 1 meV/atom) and collective cells (> 50 % of |d|^2 beyond 8.9 A).
    python displacement/strain/make_clean.py -> strain/data/strain_train_clean_sp{k}.pt, strain/host_unstable.json"""
import glob
import json
import os
import pickle

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def host_unstable():
    P = {os.path.basename(f)[:-4]: pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(HERE, "pristine_stab", "*.pkl"))}
    return {f"{k}|{s}": bool(v["dE_atom"] < -1.0) for k, d in P.items() for s, v in d.items()}


def collective(g):
    yy = g.disp.norm(dim=-1) ** 2; far = g.dist > 8.9
    return float(yy[far].sum() / max(float(yy.sum()), 1e-12)) > 0.5


if __name__ == "__main__":
    H = host_unstable(); json.dump(H, open(os.path.join(HERE, "host_unstable.json"), "w"))
    for k in range(3):
        G = torch.load(os.path.join(HERE, "data", f"strain_train_sp{k}.pt"), weights_only=False)
        C = [g for g in G if not H[f"{g.system}|{g.strain}"] and not collective(g)]
        torch.save(C, os.path.join(HERE, "data", f"strain_train_clean_sp{k}.pt"))
        print(f"split {k}: {len(G)} -> {len(C)} (stable {sum(not g.unstable for g in C)})", flush=True)
        del G, C
