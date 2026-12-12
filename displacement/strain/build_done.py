"""Build graphs for the systems whose relaxations are complete (.venv): python displacement/strain/build_done.py [--workers 8]"""
import argparse
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import build_graphs as b  # noqa: E402


def complete(f):
    sy = os.path.basename(f)[:-4]
    if os.path.exists(os.path.join(HERE, "graphs", f"{sy}.pt")):
        return None
    R = pickle.load(open(os.path.join(HERE, "sp", f"{sy}.pkl"), "rb")); X = pickle.load(open(f, "rb"))
    return os.path.join(HERE, "sp", f"{sy}.pkl") if len(X) >= sum(len(D["strains"]) for D in R["defects"]) else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "graphs"), exist_ok=True)
    todo = [x for x in map(complete, sorted(glob.glob(os.path.join(HERE, "relaxed_fc", "*.pkl")))) if x]
    print(f"{len(todo)} systems to build", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for sy, n, nu in ex.map(b.build_system, todo):
            print(f"{sy}: {n} graphs, {nu} unstable", flush=True)
