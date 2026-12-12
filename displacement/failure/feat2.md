# Chemistry: keep one group

Production recipe on the full data (team + generated antisites, vacancies, planar faults), seed 0, union splits 0–2. Stable moving structures; fail = r_disp > 0.3; bins by the true max |d|.

## Paired medians (per split, mean over the 3 splits; in brackets: splits better than the first column)

| set | metric | full model | chemistry: only own | chemistry: only partner | chemistry: only role | chemistry: only bondchem | no chemistry |
|---|---|---|---|---|---|---|---|
| team test point | median r_disp | 0.134 | 0.137 (1/3) | 0.138 (1/3) | 0.155 (0/3) | 0.139 (1/3) | 0.146 (0/3) |
| team test point | median ΔE rel. | 7.0% | 7.0% (2/3) | 8.0% (1/3) | 7.9% (2/3) | 8.1% (0/3) | 9.4% (0/3) |
| team test point | fail rate, max|d| ≥ 0.2 Å | 21.6% | 22.4% (0/3) | 19.4% (2/3) | 23.8% (0/3) | 22.4% (0/3) | 23.8% (0/3) |
| team test planar | median r_disp | 0.118 | 0.119 (1/3) | 0.119 (2/3) | 0.151 (0/3) | 0.133 (0/3) | 0.147 (0/3) |
| team test planar | median ΔE rel. | 8.9% | 8.5% (2/3) | 9.1% (1/3) | 9.8% (1/3) | 10.1% (1/3) | 11.2% (0/3) |
| team test planar | fail rate, max|d| ≥ 0.2 Å | 100.0% | 100.0% (0/3) | 100.0% (0/3) | 100.0% (0/3) | 100.0% (0/3) | 100.0% (0/3) |
| team test mixed | median r_disp | 0.195 | 0.201 (1/3) | 0.194 (2/3) | 0.226 (0/3) | 0.221 (0/3) | 0.234 (0/3) |
| team test mixed | median ΔE rel. | 6.1% | 6.8% (0/3) | 7.0% (0/3) | 7.9% (0/3) | 7.0% (1/3) | 8.3% (0/3) |
| team test mixed | fail rate, max|d| ≥ 0.2 Å | 65.3% | 65.7% (1/3) | 64.7% (1/3) | 68.1% (1/3) | 68.1% (1/3) | 70.5% (0/3) |
| new compounds point | median r_disp | 0.174 | 0.171 (2/3) | 0.172 (1/3) | 0.192 (0/3) | 0.196 (0/3) | 0.189 (0/3) |
| new compounds point | median ΔE rel. | 9.0% | 10.0% (0/3) | 9.5% (0/3) | 10.8% (0/3) | 10.9% (0/3) | 10.5% (0/3) |
| new compounds point | fail rate, max|d| ≥ 0.2 Å | 40.3% | 39.4% (2/3) | 39.4% (2/3) | 45.0% (0/3) | 47.6% (0/3) | 45.0% (0/3) |
| new compounds planar | median r_disp | 0.182 | 0.181 (2/3) | 0.187 (0/3) | 0.227 (0/3) | 0.235 (0/3) | 0.220 (0/3) |
| new compounds planar | median ΔE rel. | 11.2% | 10.6% (3/3) | 11.4% (1/3) | 12.0% (0/3) | 12.7% (0/3) | 12.4% (0/3) |
| new compounds planar | fail rate, max|d| ≥ 0.2 Å | 83.3% | 84.2% (1/3) | 85.8% (0/3) | 86.8% (0/3) | 88.1% (0/3) | 87.6% (0/3) |

## Failure rate by relaxation size (pooled over the 3 splits)

### own training compounds (split 0)

| domain | variant | <0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| point | full model | 0% (1.00×, n 46) | 0% (1.00×, n 106) | 6% (1.00×, n 327) | 14% (1.00×, n 232) | 85% (0.60×, n 34) |
| planar | full model | 0% (1.00×, n 2180) | 0% (1.00×, n 2048) | 3% (1.00×, n 838) | 24% (1.00×, n 536) | 60% (0.88×, n 288) |
| mixed | full model | 0% (1.00×, n 150) | 2% (1.00×, n 157) | 3% (1.00×, n 374) | 22% (1.00×, n 295) | 59% (0.84×, n 100) |

### team test compounds

| domain | variant | <0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| point | full model | 27% (1.02×, n 37) | 29% (1.01×, n 49) | 16% (1.01×, n 111) | 19% (1.00×, n 95) | 23% (0.97×, n 35) |
| point | chemistry: only own | 19% (1.04×, n 37) | 31% (1.02×, n 49) | 16% (1.01×, n 111) | 19% (1.00×, n 95) | 26% (0.97×, n 35) |
| point | chemistry: only partner | 35% (1.00×, n 37) | 29% (1.01×, n 49) | 15% (1.01×, n 111) | 17% (1.00×, n 95) | 23% (0.97×, n 35) |
| point | chemistry: only role | 30% (1.03×, n 37) | 35% (1.03×, n 49) | 21% (1.01×, n 111) | 21% (0.99×, n 95) | 26% (0.93×, n 35) |
| point | chemistry: only bondchem | 27% (1.00×, n 37) | 35% (1.02×, n 49) | 14% (0.99×, n 111) | 20% (0.99×, n 95) | 23% (0.95×, n 35) |
| point | no chemistry | 35% (1.01×, n 37) | 35% (1.03×, n 49) | 21% (1.01×, n 111) | 21% (0.98×, n 95) | 26% (0.94×, n 35) |
| planar | full model | 13% (1.01×, n 414) | 9% (1.00×, n 333) | 50% (0.84×, n 70) | 100% (0.24×, n 22) | – |
| planar | chemistry: only own | 15% (1.02×, n 414) | 7% (1.00×, n 333) | 53% (0.85×, n 70) | 100% (0.23×, n 22) | – |
| planar | chemistry: only partner | 12% (1.02×, n 414) | 9% (0.99×, n 333) | 47% (0.84×, n 70) | 100% (0.26×, n 22) | – |
| planar | chemistry: only role | 22% (1.01×, n 414) | 13% (0.99×, n 333) | 51% (0.80×, n 70) | 100% (0.20×, n 22) | – |
| planar | chemistry: only bondchem | 17% (1.01×, n 414) | 12% (0.99×, n 333) | 46% (0.83×, n 70) | 100% (0.21×, n 22) | – |
| planar | no chemistry | 21% (1.01×, n 414) | 14% (0.99×, n 333) | 49% (0.83×, n 70) | 100% (0.21×, n 22) | – |
| mixed | full model | 5% (1.02×, n 93) | 15% (1.01×, n 94) | 25% (1.00×, n 228) | 56% (0.92×, n 170) | 89% (0.60×, n 64) |
| mixed | chemistry: only own | 10% (1.02×, n 93) | 17% (1.01×, n 94) | 23% (0.99×, n 228) | 56% (0.93×, n 170) | 89% (0.64×, n 64) |
| mixed | chemistry: only partner | 3% (1.03×, n 93) | 17% (1.00×, n 94) | 20% (1.00×, n 228) | 55% (0.90×, n 170) | 89% (0.61×, n 64) |
| mixed | chemistry: only role | 16% (1.02×, n 93) | 19% (1.01×, n 94) | 24% (0.99×, n 228) | 60% (0.87×, n 170) | 89% (0.53×, n 64) |
| mixed | chemistry: only bondchem | 14% (1.01×, n 93) | 19% (1.00×, n 94) | 26% (0.98×, n 228) | 59% (0.88×, n 170) | 91% (0.57×, n 64) |
| mixed | no chemistry | 20% (1.01×, n 93) | 20% (1.01×, n 94) | 26% (0.99×, n 228) | 63% (0.87×, n 170) | 91% (0.56×, n 64) |

### new compounds (119 held out)

| domain | variant | <0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|
| point | full model | 30% (1.04×, n 105) | 20% (1.02×, n 138) | 19% (1.03×, n 258) | 40% (0.97×, n 186) | 31% (0.92×, n 39) |
| point | chemistry: only own | 28% (1.04×, n 105) | 16% (1.01×, n 138) | 18% (1.02×, n 258) | 40% (0.96×, n 186) | 28% (0.92×, n 39) |
| point | chemistry: only partner | 30% (1.05×, n 105) | 18% (1.01×, n 138) | 21% (1.02×, n 258) | 39% (0.96×, n 186) | 31% (0.93×, n 39) |
| point | chemistry: only role | 26% (1.02×, n 105) | 22% (1.04×, n 138) | 29% (1.03×, n 258) | 47% (0.95×, n 186) | 26% (0.92×, n 39) |
| point | chemistry: only bondchem | 31% (1.02×, n 105) | 22% (1.03×, n 138) | 29% (1.02×, n 258) | 48% (0.95×, n 186) | 38% (0.91×, n 39) |
| point | no chemistry | 32% (1.02×, n 105) | 23% (1.02×, n 138) | 28% (1.02×, n 258) | 46% (0.96×, n 186) | 31% (0.91×, n 39) |
| planar | full model | 22% (1.00×, n 1113) | 14% (1.01×, n 1182) | 34% (0.97×, n 540) | 79% (0.64×, n 456) | 97% (0.38×, n 156) |
| planar | chemistry: only own | 21% (1.01×, n 1113) | 16% (1.02×, n 1182) | 36% (0.98×, n 540) | 79% (0.64×, n 456) | 98% (0.40×, n 156) |
| planar | chemistry: only partner | 22% (1.01×, n 1113) | 14% (1.01×, n 1182) | 36% (1.01×, n 540) | 81% (0.64×, n 456) | 100% (0.40×, n 156) |
| planar | chemistry: only role | 33% (1.01×, n 1113) | 24% (1.00×, n 1182) | 40% (0.98×, n 540) | 82% (0.57×, n 456) | 100% (0.34×, n 156) |
| planar | chemistry: only bondchem | 33% (1.01×, n 1113) | 26% (1.00×, n 1182) | 37% (0.97×, n 540) | 84% (0.56×, n 456) | 100% (0.31×, n 156) |
| planar | no chemistry | 32% (1.01×, n 1113) | 25% (1.00×, n 1182) | 39% (0.97×, n 540) | 83% (0.57×, n 456) | 100% (0.32×, n 156) |

Cells: failure rate (median |pred|/|true|, n).
