"""QC + split of the generated planar graphs: drop non-converged relaxations; the 119 held-out gen_v1 compounds
(superset_point_gen_v1_test.pt) -> superset_planar_gen_v1_test.pt (all cells), the rest -> _train.pt (QC)."""
import os
import numpy as np
import torch
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
G = torch.load(os.path.join(D, "superset_planar_gen_v1.pt"), weights_only=False)
T = torch.load(os.path.join(D, "superset_planar.pt"), weights_only=False)
tc = {g.folder[4:] for g in torch.load(os.path.join(D, "superset_point_gen_v1_test.pt"), weights_only=False)}
for n, S in (("team", T), ("gen", G)):
    st = [g for g in S if not g.unstable]; d = np.array([g.dE_total for g in st]); md = np.array([g.max_disp for g in st])
    print(f"{n}: {len(S)} cells, unstable {np.mean([g.unstable for g in S]):.2f}, dE q10/50/90 {np.percentile(d, [10, 50, 90]).round(3)}, "
          f"max|d| q50/90 {np.percentile(md, [50, 90]).round(3)}")
print("not converged:", sum(not g.conv for g in G))
c = lambda g: f"{g.element_a}-{g.element_b}"  # noqa: E731
tr = [g for g in G if g.conv and c(g) not in tc]; te = [g for g in G if c(g) in tc]
torch.save(tr, os.path.join(D, "superset_planar_gen_v1_train.pt")); torch.save(te, os.path.join(D, "superset_planar_gen_v1_test.pt"))
print(f"train {len(tr)} (stable {sum(not g.unstable for g in tr)}) | test {len(te)} (stable {sum(not g.unstable for g in te)}), "
      f"{len({c(g) for g in te})} compounds")
