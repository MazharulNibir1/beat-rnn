| ID | Claim | Paper | Ours | Status | Note |
|---|---|---|---|---|---|
| R1 | Validation RMSE | 0.13 | best per seed: 0.079 [0.068, 0.092] | reproduced | 12/12 trained seeds reach 0.13 |
| R2 | Tempo kept in continuation, 7 tempi (median ITI error) | ~11% at 5 Hz | 0.00669 [0.00282, 0.0152] | reproduced | 12/12 trained seeds meet the criterion |
| R3 | Interpolates and extrapolates (oscillating cue range) | 0.18 to 0.95 | 0.125 [0.09, 0.18] to 1.02 [0.85, 1.07] | reproduced | 12/12 trained seeds meet the criterion |
| R4 | Unit groups Tap-E, Int-E, Tap-I, Int-I | 86, 14, 72, 28% | 77, 23, 25, 75% (medians) | not reproduced | 0/12 trained seeds meet the criterion |
| R5 | Variance in top 3 PCs of the rates | 61% | 0.991 [0.981, 0.993] | not reproduced | 0/12 trained seeds meet the criterion |
| R6 | Circumference mean and SD rise with period (Spearman) | qualitative | mean 1 [1, 1], SD 1 [0.893, 1] | reproduced | 11/12 trained seeds meet the criterion; noise-free control, mean: 1 [1, 1] |
| R7 | Silencing: share of cues still oscillating without Int-E / Tap-E / Tap-I / Int-I | most / 0 / 0 / narrow | 0.00 / 0.00 / 0.00 / 0.00 (medians) | not reproduced | 0/12 trained seeds meet the criterion |
| R8 | Steady state at low and high cue | all of -0.5, -0.2, 1.5, 2.0 | -0.5: 12/12, -0.2: 12/12, 1.5: 12/12, 2.0: 12/12 | reproduced | 12/12 trained seeds meet the criterion |
| R9 | Low-cue onset through a saddle-node | cue 0.18 | 0.125 [0.09, 0.18] | partial | 0/12 trained seeds meet the criterion |
| R10 | High-cue end through a Hopf | cue ~0.95 | 1.02 [0.85, 1.07] | partial | 8/12 trained seeds meet the criterion |
| R11 | Variance in the Fig 5 plane, 2 and 3 PCs | 80%, 85% | 0.935 [0.888, 0.959], 0.959 [0.915, 0.976] | not reproduced | 1/12 trained seeds meet the criterion |
| R12 | Group-averaged weights W_kj | xx 8.949, xy -7.4, xz -2.952, yx 9.123, yy -7.386, yz -3.072, zx 8.935, zy -7.817, zz -2.599 | xx 0.94, xy -0.46, xz -2.07, yx 0.39, yy -0.33, yz -2.38, zx 0.19, zy -0.88, zz -0.59 (medians) | not reproduced | 0/12 trained seeds meet the criterion |
| R13 | Firing order across tempi better preserved in I than E (circular corr.) | qualitative | I 0.984 [0.965, 0.986], E 0.997 [0.994, 0.998] | not reproduced | 0/12 trained seeds meet the criterion |
