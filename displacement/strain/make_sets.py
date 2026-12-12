"""Combine strain/graphs/<system>.pt into training / test files (.venv).
    python displacement/strain/make_sets.py [--train-strains -10,-6,-3,0,3,6,10]
  strain/data/strain_train.pt        every system, the training strains, all defects (train_disp --point-extra: compounds of
                                     the union split follow it, the 12 non-team systems are training-only)
  strain/data/strain_train_sp{k}.pt  as strain_train.pt without the test compounds of split k (used for training)
  strain/data/strain_test_sp{k}.pt   test compounds of union split k (rng 1000+k, 70/15/15 as train_disp), ALL 21 strains
                                     (strains not used in training = interpolation test)
  strain/data/sets.json              counts and the compound lists
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); DISP = os.path.dirname(HERE); sys.path.insert(0, DISP)
import train_disp as T  # noqa: E402


def split_parts(keys, seed, frac=(0.7, 0.15)):
    keys = sorted(keys); rng = np.random.default_rng(1000 + seed); rng.shuffle(keys)
    n1 = int(round(frac[0] * len(keys))); n2 = n1 + int(round(frac[1] * len(keys)))
    return {k: (0 if i < n1 else 1 if i < n2 else 2) for i, k in enumerate(keys)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train-strains", default="-10,-6,-3,0,3,6,10")
    a = ap.parse_args()
    ts = {int(x) for x in a.train_strains.split(",")}
    os.environ.setdefault("DISP_DATA_DIR", os.path.join(DISP, "data"))
    keys = T.union_keys()
    G = []
    for f in sorted(glob.glob(os.path.join(HERE, "graphs", "*.pt"))):
        G += torch.load(f, weights_only=False)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    key = lambda g: f"{g.element_a}-{g.element_b}"  # noqa: E731
    tr = [g for g in G if g.strain in ts]
    torch.save(tr, os.path.join(HERE, "data", "strain_train.pt"))
    info = dict(train_strains=sorted(ts), n_graphs=len(G), n_train_file=len(tr), n_unstable=sum(g.unstable for g in G),
                systems=len({g.system for g in G}), in_union=sorted({key(g) for g in G} & keys),
                not_in_union=sorted({key(g) for g in G} - keys), splits={})
    for k in range(3):
        part = split_parts(keys, k)
        te = [g for g in G if part.get(key(g)) == 2]
        torch.save(te, os.path.join(HERE, "data", f"strain_test_sp{k}.pt"))
        # training extra for split k without its test compounds: the team test set of train_disp stays identical to the
        # models without strain data (comparable), the strain test compounds are scored separately (eval_strain.py)
        torch.save([g for g in tr if part.get(key(g), 0) != 2], os.path.join(HERE, "data", f"strain_train_sp{k}.pt"))
        info["splits"][k] = dict(test_graphs=len(te), test_compounds=sorted({key(g) for g in te}),
                                 train_compounds=len({key(g) for g in G if part.get(key(g), 0) == 0}),
                                 val_compounds=len({key(g) for g in G if part.get(key(g)) == 1}))
        print(f"split {k}: test {len(te)} graphs, {len(info['splits'][k]['test_compounds'])} compounds", flush=True)
    json.dump(info, open(os.path.join(HERE, "data", "sets.json"), "w"), indent=1)
    print(f"{len(G)} graphs ({info['systems']} systems, {info['n_unstable']} unstable), train file {len(tr)}; "
          f"{len(info['in_union'])} compounds in the union split, {len(info['not_in_union'])} training-only", flush=True)


if __name__ == "__main__":
    main()
