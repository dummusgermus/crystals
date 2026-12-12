# Large relaxations: loss variants

Production recipe on the full data (team + generated antisites, vacancies, planar faults), seed 0, union splits 0–2. Stable moving structures; fail = r_disp > 0.3; bins by the true max |d|.

## Paired medians (per split, mean over the 3 splits; in brackets: splits better than the first column)

| set | metric | L1 (current) | L1 + magnitude weight | MSE | MSE + magnitude weight |
|---|---|---|---|---|---|
| team test point | median r_disp | 0.134 | 0.135 (2/3) | 0.164 (0/3) | 0.165 (0/3) |
| team test point | median ΔE rel. | 7.0% | 7.2% (1/3) | 6.7% (3/3) | 7.0% (2/3) |
| team test point | fail rate, max|d| ≥ 0.2 Å | 21.6% | 20.7% (1/3) | 21.5% (1/3) | 23.0% (0/3) |
| team test planar | median r_disp | 0.118 | 0.120 (1/3) | 0.152 (0/3) | 0.151 (0/3) |
| team test planar | median ΔE rel. | 8.9% | 7.8% (3/3) | 8.5% (2/3) | 8.3% (2/3) |
| team test planar | fail rate, max|d| ≥ 0.2 Å | 100.0% | 100.0% (0/3) | 100.0% (0/3) | 100.0% (0/3) |
| team test mixed | median r_disp | 0.195 | 0.199 (1/3) | 0.239 (0/3) | 0.240 (0/3) |
| team test mixed | median ΔE rel. | 6.1% | 6.1% (1/3) | 6.9% (0/3) | 6.8% (1/3) |
| team test mixed | fail rate, max|d| ≥ 0.2 Å | 65.3% | 66.7% (0/3) | 71.5% (0/3) | 70.9% (0/3) |
| new compounds point | median r_disp | 0.174 | 0.177 (0/3) | 0.201 (0/3) | 0.211 (0/3) |
| new compounds point | median ΔE rel. | 9.0% | 9.4% (0/3) | 9.6% (0/3) | 8.8% (2/3) |
| new compounds point | fail rate, max|d| ≥ 0.2 Å | 40.3% | 39.4% (1/3) | 44.2% (0/3) | 46.8% (0/3) |
| new compounds planar | median r_disp | 0.182 | 0.185 (0/3) | 0.218 (0/3) | 0.214 (0/3) |
| new compounds planar | median ΔE rel. | 11.2% | 10.6% (3/3) | 11.1% (2/3) | 11.3% (1/3) |
| new compounds planar | fail rate, max|d| ≥ 0.2 Å | 83.3% | 81.9% (2/3) | 80.2% (3/3) | 79.9% (3/3) |

## Failure rate by relaxation size (pooled over the 3 splits)

### own training compounds (split 0)

| domain | variant | <0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| point | L1 (current) | 0% (1.00×, n 46) | 0% (1.00×, n 106) | 6% (1.00×, n 327) | 14% (1.00×, n 232) | 85% (0.60×, n 34) |
| point | L1 + magnitude weight | 0% (1.00×, n 46) | 0% (1.00×, n 106) | 6% (1.00×, n 327) | 14% (1.00×, n 232) | 79% (0.62×, n 34) |
| point | MSE | 2% (0.99×, n 46) | 0% (0.99×, n 106) | 6% (1.00×, n 327) | 13% (1.00×, n 232) | 71% (0.69×, n 34) |
| point | MSE + magnitude weight | 2% (1.00×, n 46) | 0% (1.00×, n 106) | 6% (1.00×, n 327) | 13% (1.00×, n 232) | 71% (0.70×, n 34) |
| planar | L1 (current) | 0% (1.00×, n 2180) | 0% (1.00×, n 2048) | 3% (1.00×, n 838) | 24% (1.00×, n 536) | 60% (0.88×, n 288) |
| planar | L1 + magnitude weight | 0% (1.00×, n 2180) | 0% (1.00×, n 2048) | 2% (1.00×, n 838) | 15% (1.00×, n 536) | 42% (0.96×, n 288) |
| planar | MSE | 0% (1.00×, n 2180) | 0% (1.00×, n 2048) | 1% (1.00×, n 838) | 3% (1.00×, n 536) | 7% (1.00×, n 288) |
| planar | MSE + magnitude weight | 0% (1.00×, n 2180) | 0% (1.00×, n 2048) | 1% (1.00×, n 838) | 3% (1.00×, n 536) | 6% (1.00×, n 288) |
| mixed | L1 (current) | 0% (1.00×, n 150) | 2% (1.00×, n 157) | 3% (1.00×, n 374) | 22% (1.00×, n 295) | 59% (0.84×, n 100) |
| mixed | L1 + magnitude weight | 0% (1.00×, n 150) | 2% (1.00×, n 157) | 2% (1.00×, n 374) | 22% (1.00×, n 295) | 58% (0.84×, n 100) |
| mixed | MSE | 0% (1.00×, n 150) | 1% (1.00×, n 157) | 1% (1.00×, n 374) | 14% (1.00×, n 295) | 49% (0.96×, n 100) |
| mixed | MSE + magnitude weight | 0% (1.00×, n 150) | 1% (1.00×, n 157) | 1% (1.00×, n 374) | 14% (1.00×, n 295) | 50% (0.94×, n 100) |

### team test compounds

| domain | variant | <0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| point | L1 (current) | 27% (1.02×, n 37) | 29% (1.01×, n 49) | 16% (1.01×, n 111) | 19% (1.00×, n 95) | 23% (0.97×, n 35) |
| point | L1 + magnitude weight | 30% (1.03×, n 37) | 31% (1.02×, n 49) | 16% (1.01×, n 111) | 18% (1.00×, n 95) | 23% (0.97×, n 35) |
| point | MSE | 51% (1.04×, n 37) | 35% (1.02×, n 49) | 24% (1.01×, n 111) | 20% (0.99×, n 95) | 23% (0.97×, n 35) |
| point | MSE + magnitude weight | 51% (1.03×, n 37) | 41% (1.05×, n 49) | 24% (1.01×, n 111) | 22% (1.00×, n 95) | 23% (0.98×, n 35) |
| planar | L1 (current) | 13% (1.01×, n 414) | 9% (1.00×, n 333) | 50% (0.84×, n 70) | 100% (0.24×, n 22) | – |
| planar | L1 + magnitude weight | 11% (1.02×, n 414) | 10% (1.00×, n 333) | 51% (0.85×, n 70) | 100% (0.24×, n 22) | – |
| planar | MSE | 17% (1.02×, n 414) | 12% (1.00×, n 333) | 64% (0.85×, n 70) | 100% (0.28×, n 22) | – |
| planar | MSE + magnitude weight | 18% (1.02×, n 414) | 13% (1.00×, n 333) | 56% (0.85×, n 70) | 100% (0.26×, n 22) | – |
| mixed | L1 (current) | 5% (1.02×, n 93) | 15% (1.01×, n 94) | 25% (1.00×, n 228) | 56% (0.92×, n 170) | 89% (0.60×, n 64) |
| mixed | L1 + magnitude weight | 2% (1.02×, n 93) | 18% (1.01×, n 94) | 22% (1.00×, n 228) | 58% (0.92×, n 170) | 89% (0.61×, n 64) |
| mixed | MSE | 14% (1.03×, n 93) | 19% (1.01×, n 94) | 26% (1.00×, n 228) | 64% (0.94×, n 170) | 91% (0.62×, n 64) |
| mixed | MSE + magnitude weight | 12% (1.02×, n 93) | 19% (1.02×, n 94) | 24% (1.00×, n 228) | 64% (0.92×, n 170) | 89% (0.62×, n 64) |

### new compounds (119 held out)

| domain | variant | <0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| point | L1 (current) | 30% (1.04×, n 105) | 20% (1.02×, n 138) | 19% (1.03×, n 258) | 40% (0.97×, n 186) | 31% (0.92×, n 39) |
| point | L1 + magnitude weight | 27% (1.03×, n 105) | 20% (1.02×, n 138) | 21% (1.03×, n 258) | 39% (0.97×, n 186) | 31% (0.92×, n 39) |
| point | MSE | 43% (1.04×, n 105) | 28% (1.02×, n 138) | 28% (1.03×, n 258) | 45% (0.99×, n 186) | 31% (0.94×, n 39) |
| point | MSE + magnitude weight | 50% (1.03×, n 105) | 22% (1.02×, n 138) | 28% (1.03×, n 258) | 48% (0.98×, n 186) | 31% (0.93×, n 39) |
| planar | L1 (current) | 22% (1.00×, n 1113) | 14% (1.01×, n 1182) | 34% (0.97×, n 540) | 79% (0.64×, n 456) | 97% (0.38×, n 156) |
| planar | L1 + magnitude weight | 23% (1.01×, n 1113) | 15% (1.01×, n 1182) | 35% (0.99×, n 540) | 77% (0.71×, n 456) | 96% (0.42×, n 156) |
| planar | MSE | 33% (1.02×, n 1113) | 22% (1.02×, n 1182) | 37% (1.02×, n 540) | 77% (0.77×, n 456) | 91% (0.48×, n 156) |
| planar | MSE + magnitude weight | 31% (1.02×, n 1113) | 24% (1.02×, n 1182) | 39% (1.02×, n 540) | 76% (0.79×, n 456) | 91% (0.51×, n 156) |

Cells: failure rate (median |pred|/|true|, n).
