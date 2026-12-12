# Large relaxations, round 2: architecture

Production recipe on the full data (team + generated antisites, vacancies, planar faults), seed 0, union splits 0–2. Stable moving structures; fail = r_disp > 0.3; bins by the true max |d|.

## Paired medians (per split, mean over the 3 splits; in brackets: splits better than the first column)

| set | metric | L1 (current) | L1 + magnitude gate | L1 + gate, no vector norm | L1 + weight decay 1e-3 |
|---|---|---|---|---|---|
| team test point | median r_disp | 0.134 | 0.136 (2/3) | 0.133 (2/3) | 0.144 (1/3) |
| team test point | median ΔE rel. | 7.0% | 6.4% (3/3) | 7.0% (2/3) | 7.1% (1/3) |
| team test point | fail rate, max|d| ≥ 0.2 Å | 21.6% | 18.5% (3/3) | 20.7% (1/3) | 22.2% (0/3) |
| team test planar | median r_disp | 0.118 | 0.111 (2/3) | 0.107 (3/3) | 0.119 (0/3) |
| team test planar | median ΔE rel. | 8.9% | 8.4% (2/3) | 7.5% (3/3) | 8.7% (2/3) |
| team test planar | fail rate, max|d| ≥ 0.2 Å | 100.0% | 100.0% (0/3) | 100.0% (0/3) | 100.0% (0/3) |
| team test mixed | median r_disp | 0.195 | 0.190 (2/3) | 0.179 (3/3) | 0.196 (1/3) |
| team test mixed | median ΔE rel. | 6.1% | 5.9% (2/3) | 6.0% (1/3) | 6.0% (2/3) |
| team test mixed | fail rate, max|d| ≥ 0.2 Å | 65.3% | 65.5% (1/3) | 62.6% (3/3) | 66.1% (1/3) |
| new compounds point | median r_disp | 0.174 | 0.169 (2/3) | 0.161 (3/3) | 0.176 (1/3) |
| new compounds point | median ΔE rel. | 9.0% | 9.8% (0/3) | 10.5% (1/3) | 9.3% (0/3) |
| new compounds point | fail rate, max|d| ≥ 0.2 Å | 40.3% | 41.6% (0/3) | 40.3% (1/3) | 37.7% (2/3) |
| new compounds planar | median r_disp | 0.182 | 0.184 (0/3) | 0.170 (3/3) | 0.179 (3/3) |
| new compounds planar | median ΔE rel. | 11.2% | 10.8% (1/3) | 10.2% (3/3) | 10.4% (2/3) |
| new compounds planar | fail rate, max|d| ≥ 0.2 Å | 83.3% | 83.3% (1/3) | 83.2% (1/3) | 83.0% (1/3) |

## Failure rate by relaxation size (pooled over the 3 splits)

### own training compounds (split 0)

| domain | variant | <0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| point | L1 (current) | 0% (1.00×, n 46) | 0% (1.00×, n 106) | 6% (1.00×, n 327) | 14% (1.00×, n 232) | 85% (0.60×, n 34) |
| point | L1 + magnitude gate | 0% (1.00×, n 46) | 0% (1.00×, n 106) | 6% (1.00×, n 327) | 14% (1.00×, n 232) | 88% (0.59×, n 34) |
| point | L1 + gate, no vector norm | 0% (1.00×, n 46) | 0% (1.00×, n 106) | 6% (1.00×, n 327) | 14% (1.00×, n 232) | 88% (0.58×, n 34) |
| point | L1 + weight decay 1e-3 | 0% (1.00×, n 46) | 0% (1.00×, n 106) | 6% (1.00×, n 327) | 14% (1.00×, n 232) | 88% (0.59×, n 34) |
| planar | L1 (current) | 0% (1.00×, n 2180) | 0% (1.00×, n 2048) | 3% (1.00×, n 838) | 24% (1.00×, n 536) | 60% (0.88×, n 288) |
| planar | L1 + magnitude gate | 0% (1.00×, n 2180) | 0% (1.00×, n 2048) | 3% (1.00×, n 838) | 23% (1.00×, n 536) | 56% (0.91×, n 288) |
| planar | L1 + gate, no vector norm | 0% (1.00×, n 2180) | 0% (1.00×, n 2048) | 3% (1.00×, n 838) | 43% (0.99×, n 536) | 93% (0.20×, n 288) |
| planar | L1 + weight decay 1e-3 | 0% (1.00×, n 2180) | 0% (1.00×, n 2048) | 3% (1.00×, n 838) | 21% (1.00×, n 536) | 57% (0.91×, n 288) |
| mixed | L1 (current) | 0% (1.00×, n 150) | 2% (1.00×, n 157) | 3% (1.00×, n 374) | 22% (1.00×, n 295) | 59% (0.84×, n 100) |
| mixed | L1 + magnitude gate | 0% (1.00×, n 150) | 2% (1.00×, n 157) | 2% (1.00×, n 374) | 21% (1.00×, n 295) | 60% (0.83×, n 100) |
| mixed | L1 + gate, no vector norm | 0% (1.00×, n 150) | 2% (1.00×, n 157) | 4% (1.00×, n 374) | 25% (1.00×, n 295) | 62% (0.81×, n 100) |
| mixed | L1 + weight decay 1e-3 | 0% (1.00×, n 150) | 2% (1.00×, n 157) | 2% (1.00×, n 374) | 22% (1.00×, n 295) | 59% (0.83×, n 100) |

### team test compounds

| domain | variant | <0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| point | L1 (current) | 27% (1.02×, n 37) | 29% (1.01×, n 49) | 16% (1.01×, n 111) | 19% (1.00×, n 95) | 23% (0.97×, n 35) |
| point | L1 + magnitude gate | 22% (1.03×, n 37) | 22% (1.02×, n 49) | 17% (1.01×, n 111) | 16% (1.00×, n 95) | 23% (0.98×, n 35) |
| point | L1 + gate, no vector norm | 16% (1.01×, n 37) | 22% (1.02×, n 49) | 16% (1.00×, n 111) | 18% (1.00×, n 95) | 23% (0.98×, n 35) |
| point | L1 + weight decay 1e-3 | 24% (1.04×, n 37) | 29% (1.02×, n 49) | 19% (1.00×, n 111) | 20% (1.00×, n 95) | 23% (0.97×, n 35) |
| planar | L1 (current) | 13% (1.01×, n 414) | 9% (1.00×, n 333) | 50% (0.84×, n 70) | 100% (0.24×, n 22) | – |
| planar | L1 + magnitude gate | 13% (1.01×, n 414) | 9% (1.00×, n 333) | 47% (0.84×, n 70) | 100% (0.23×, n 22) | – |
| planar | L1 + gate, no vector norm | 11% (1.01×, n 414) | 6% (1.00×, n 333) | 44% (0.87×, n 70) | 100% (0.22×, n 22) | – |
| planar | L1 + weight decay 1e-3 | 10% (1.02×, n 414) | 9% (1.00×, n 333) | 53% (0.83×, n 70) | 100% (0.24×, n 22) | – |
| mixed | L1 (current) | 5% (1.02×, n 93) | 15% (1.01×, n 94) | 25% (1.00×, n 228) | 56% (0.92×, n 170) | 89% (0.60×, n 64) |
| mixed | L1 + magnitude gate | 8% (1.03×, n 93) | 13% (1.01×, n 94) | 24% (1.00×, n 228) | 56% (0.92×, n 170) | 89% (0.61×, n 64) |
| mixed | L1 + gate, no vector norm | 6% (1.02×, n 93) | 12% (1.01×, n 94) | 22% (1.00×, n 228) | 52% (0.92×, n 170) | 89% (0.63×, n 64) |
| mixed | L1 + weight decay 1e-3 | 4% (1.02×, n 93) | 17% (1.01×, n 94) | 22% (1.00×, n 228) | 58% (0.92×, n 170) | 88% (0.63×, n 64) |

### new compounds (119 held out)

| domain | variant | <0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| point | L1 (current) | 30% (1.04×, n 105) | 20% (1.02×, n 138) | 19% (1.03×, n 258) | 40% (0.97×, n 186) | 31% (0.92×, n 39) |
| point | L1 + magnitude gate | 26% (1.04×, n 105) | 16% (1.02×, n 138) | 20% (1.03×, n 258) | 42% (0.98×, n 186) | 31% (0.93×, n 39) |
| point | L1 + gate, no vector norm | 27% (1.05×, n 105) | 23% (1.02×, n 138) | 21% (1.03×, n 258) | 40% (0.98×, n 186) | 31% (0.92×, n 39) |
| point | L1 + weight decay 1e-3 | 22% (1.03×, n 105) | 20% (1.02×, n 138) | 19% (1.02×, n 258) | 37% (0.96×, n 186) | 31% (0.92×, n 39) |
| planar | L1 (current) | 22% (1.00×, n 1113) | 14% (1.01×, n 1182) | 34% (0.97×, n 540) | 79% (0.64×, n 456) | 97% (0.38×, n 156) |
| planar | L1 + magnitude gate | 23% (1.01×, n 1113) | 16% (1.01×, n 1182) | 30% (0.99×, n 540) | 78% (0.67×, n 456) | 98% (0.41×, n 156) |
| planar | L1 + gate, no vector norm | 19% (1.00×, n 1113) | 14% (1.01×, n 1182) | 30% (0.96×, n 540) | 77% (0.43×, n 456) | 100% (0.11×, n 156) |
| planar | L1 + weight decay 1e-3 | 22% (1.00×, n 1113) | 14% (1.01×, n 1182) | 35% (0.97×, n 540) | 78% (0.67×, n 456) | 97% (0.39×, n 156) |

Cells: failure rate (median |pred|/|true|, n).
