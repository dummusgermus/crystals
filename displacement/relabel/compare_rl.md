# Retrain on the corrected planar labels

Median r_disp / fail rate (r > 0.3) / median relative ΔE, stable cells, mean of 3 splits (paired: splits where the corrected-label model is better). 'only changed' = relabelled cells only.

## scored against the old labels

| set | n | trained on old labels: r / fail / ΔE | trained on corrected labels: r / fail / ΔE | rl better (r) |
|---|---|---|---|---|
| team point | 110 | 0.134 / 22% / 7.0% | 0.138 / 22% / 8.4% | 0/3 |
| team planar | 279 | 0.118 / 17% / 8.9% | 0.133 / 22% / 9.2% | 0/3 |
| team planar (only changed) | 15 | 0.154 / 31% / 8.9% | 0.923 / 77% / 52.9% | 0/3 |
| team mixed | 216 | 0.195 / 35% / 6.1% | 0.208 / 35% / 5.9% | 1/3 |
| new point | 121 | 0.177 / 24% / 7.6% | 0.178 / 26% / 7.0% | 2/3 |
| new vac | 123 | 0.166 / 30% / 10.6% | 0.176 / 31% / 11.2% | 0/3 |
| new planar | 1149 | 0.182 / 32% / 11.2% | 0.243 / 44% / 18.1% | 0/3 |
| new planar (only changed) | 268 | 0.240 / 40% / 13.1% | 0.975 / 79% / 97.9% | 0/3 |

## scored against the corrected labels

| set | n | trained on old labels: r / fail / ΔE | trained on corrected labels: r / fail / ΔE | rl better (r) |
|---|---|---|---|---|
| team point | 110 | 0.134 / 22% / 7.0% | 0.138 / 22% / 8.4% | 0/3 |
| team planar | 279 | 0.126 / 21% / 10.2% | 0.134 / 23% / 9.0% | 2/3 |
| team planar (only changed) | 15 | 0.957 / 100% / 44.2% | 1.018 / 100% / 39.0% | 0/3 |
| team mixed | 216 | 0.195 / 35% / 6.1% | 0.208 / 35% / 5.9% | 1/3 |
| new point | 121 | 0.177 / 24% / 7.6% | 0.178 / 26% / 7.0% | 2/3 |
| new vac | 123 | 0.166 / 30% / 10.6% | 0.176 / 31% / 11.2% | 0/3 |
| new planar | 1065 | 0.226 / 42% / 15.0% | 0.243 / 44% / 15.3% | 0/3 |
| new planar (only changed) | 184 | 0.992 / 100% / 72.4% | 0.999 / 100% / 49.5% | 0/3 |

