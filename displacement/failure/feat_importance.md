# Feature importance (leave-group-out, paired over 3 union splits)

Relative change of the median error when a feature group is removed (+ = worse). Mean over splits; brackets: splits worse than the full model.

## positions: median r_disp

| removed | team point | team planar | team mixed | new point | new planar |
|---|---|---|---|---|---|
| own-element descriptors | +6% (3/3) | -0% (1/3) | +2% (2/3) | +4% (3/3) | -2% (0/3) |
| partner-element descriptors | +2% (2/3) | -2% (2/3) | +2% (2/3) | +0% (1/3) | -3% (1/3) |
| A/B site role | +7% (2/3) | -3% (0/3) | -3% (0/3) | -0% (2/3) | +2% (2/3) |
| bond chemistry (d/(r_i+r_j), |ΔEN|) | -1% (2/3) | -3% (1/3) | -2% (0/3) | -3% (0/3) | -0% (1/3) |
| initial per-atom energy | +4% (2/3) | -9% (0/3) | -1% (1/3) | -2% (1/3) | +2% (2/3) |
| initial forces | +30% (3/3) | +123% (3/3) | +65% (3/3) | +48% (3/3) | +84% (3/3) |
| defect / fault location | +6% (3/3) | +11% (3/3) | -2% (1/3) | +5% (3/3) | +6% (3/3) |
| ring (cycle) counts | +2% (2/3) | -4% (1/3) | -4% (0/3) | +1% (1/3) | -1% (0/3) |
| ALL chemistry (4 groups) | +10% (3/3) | +26% (3/3) | +20% (3/3) | +9% (3/3) | +21% (3/3) |
| ALL local physics (energy + forces) | +35% (3/3) | +131% (3/3) | +72% (3/3) | +48% (3/3) | +85% (3/3) |
| ALL structure (defect + rings) | +9% (3/3) | +2% (2/3) | -1% (1/3) | +4% (3/3) | +6% (3/3) |
| everything (geometry only) | +538% (3/3) | +545% (3/3) | +381% (3/3) | +470% (3/3) | +406% (3/3) |

Redundancy (bundle vs sum of its single groups, mean over sets):

- ALL chemistry (4 groups): removing together +17%, sum of singles +1%
- ALL local physics (energy + forces): removing together +74%, sum of singles +69%
- ALL structure (defect + rings): removing together +4%, sum of singles +4%

## energy: median relative ΔE

| removed | team point | team planar | team mixed | new point | new planar |
|---|---|---|---|---|---|
| own-element descriptors | +0% (1/3) | +9% (2/3) | +12% (3/3) | +16% (3/3) | -5% (1/3) |
| partner-element descriptors | +3% (2/3) | -9% (1/3) | +1% (2/3) | +7% (3/3) | -7% (0/3) |
| A/B site role | -1% (1/3) | +6% (1/3) | +1% (2/3) | +12% (2/3) | -1% (1/3) |
| bond chemistry (d/(r_i+r_j), |ΔEN|) | -8% (0/3) | +1% (1/3) | +13% (3/3) | -0% (2/3) | -11% (0/3) |
| initial per-atom energy | +3% (1/3) | -6% (2/3) | +3% (2/3) | +7% (3/3) | -3% (1/3) |
| initial forces | +75% (3/3) | +155% (3/3) | +121% (3/3) | +88% (3/3) | +90% (3/3) |
| defect / fault location | +8% (2/3) | -2% (2/3) | +8% (2/3) | +15% (3/3) | -6% (1/3) |
| ring (cycle) counts | -2% (1/3) | -9% (1/3) | -1% (2/3) | +16% (2/3) | -3% (1/3) |
| ALL chemistry (4 groups) | +33% (3/3) | +25% (3/3) | +36% (3/3) | +17% (3/3) | +11% (3/3) |
| ALL local physics (energy + forces) | +99% (3/3) | +162% (3/3) | +108% (3/3) | +66% (3/3) | +92% (3/3) |
| ALL structure (defect + rings) | -1% (1/3) | -9% (1/3) | -4% (1/3) | +5% (2/3) | -8% (0/3) |
| everything (geometry only) | +902% (3/3) | +716% (3/3) | +650% (3/3) | +724% (3/3) | +511% (3/3) |

Redundancy (bundle vs sum of its single groups, mean over sets):

- ALL chemistry (4 groups): removing together +24%, sum of singles +7%
- ALL local physics (energy + forces): removing together +106%, sum of singles +106%
- ALL structure (defect + rings): removing together -3%, sum of singles +5%

