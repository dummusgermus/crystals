"""Reader for the antisite strain scan (antisite_strain_scan/, GRACE-2L-SMAX-large, 3x3x3 C15 supercells, 648 atoms).
Layout: <A>-<B>-<icsd>/<X>_on_<A|B>/<A>-<B>-<icsd>-<from_id>-<X>-{n|p}<s>_pct.dump  (relaxed at strain s %, -10..10)
        .../<...>-p0_pct-initial.dump  (pristine relaxed lattice with the substitution, unrelaxed)
        <A>-<B>-<icsd>/pristine/<A>-<B>-<icsd>-none-none-{n|p}<s>_pct.dump
Dumps: id type x y z c_pe (no forces). type 1 = A, 2 = B, 3 = substituent X.
"""
import os
import re

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "antisite_strain_scan")
STRAINS = list(range(-10, 11))


def read(path):
    with open(path) as fh:
        lines = fh.readlines()
    n = int(lines[3]); hdr = lines[4].split()
    b = np.array([[float(v) for v in lines[5 + k].split()] for k in range(3)])
    xy, xz, yz = (b[0, 2], b[1, 2], b[2, 2]) if len(hdr) > 6 else (0.0, 0.0, 0.0)
    xlo = b[0, 0] - min(0.0, xy, xz, xy + xz); xhi = b[0, 1] - max(0.0, xy, xz, xy + xz)
    ylo = b[1, 0] - min(0.0, yz); yhi = b[1, 1] - max(0.0, yz)
    cell = np.array([[xhi - xlo, 0, 0], [xy, yhi - ylo, 0], [xz, yz, b[2, 1] - b[2, 0]]])
    cols = lines[8].split()[2:]
    arr = np.array([l.split() for l in lines[9:9 + n]], dtype=float)
    d = {c: arr[:, k] for k, c in enumerate(cols)}
    o = np.argsort(d["id"])
    return dict(ids=d["id"][o].astype(int), type=d["type"][o].astype(int), pos=np.stack([d["x"], d["y"], d["z"]], 1)[o],
                pe=d["c_pe"][o], cell=cell, origin=np.array([xlo, ylo, b[2, 0]]))


def tag(s):
    return f"{'n' if s < 0 else 'p'}{abs(s)}_pct"


def systems():
    return sorted(f for f in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, f)))


def defects(system):
    """[(case dir, from_id, X)] for one system."""
    out = []
    for c in sorted(os.listdir(os.path.join(ROOT, system))):
        if c == "pristine":
            continue
        f = [x for x in os.listdir(os.path.join(ROOT, system, c)) if x.endswith("-p0_pct.dump")][0]
        m = re.match(rf"{re.escape(system)}-(\d+)-(\w+)-p0_pct\.dump", f)
        out.append((c, int(m.group(1)), m.group(2)))
    return out


def path(system, case, from_id, X, s, initial=False):
    if case == "pristine":
        return os.path.join(ROOT, system, "pristine", f"{system}-none-none-{tag(s)}.dump")
    return os.path.join(ROOT, system, case, f"{system}-{from_id}-{X}-{tag(s)}{'-initial' if initial else ''}.dump")


def pbc_disp(p1, H1, p0, H0):
    """displacement of p1 (cell H1) relative to p0 (cell H0) in fractional coordinates mapped with H1, PBC."""
    s = p1 @ np.linalg.inv(H1) - p0 @ np.linalg.inv(H0); s -= np.round(s)
    return s @ H1
