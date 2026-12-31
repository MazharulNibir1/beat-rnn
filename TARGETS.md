# Target claims and success criteria

Written 2026-12-30, before any model of ours was simulated or trained. Do not edit criteria after a full run;
if one turns out badly designed, say so in the README and leave it here unchanged.
"~" marks a paper value read off a figure by eye (approximate). "Ours" values go to `results/`.

Status rule: **reproduced** = criterion met; **partial** = qualitative statement holds but the numeric band
is missed, or it holds in only some seeds (at least half); **not reproduced** = otherwise.
For RNN claims "met" means in >= 80% of trained seeds. Seeds that never train are counted, not dropped.

## A. Reduced model (Table 1 parameters; deterministic, no training)

| ID | Paper claim (source) | Paper value | Criterion |
|---|---|---|---|
| M1 | Hopf point, 3-variable model (Fig 3e) | I_cc = 1.57 | within 0.02 |
| M2 | Onset of oscillation at the saddle-node (Fig 3e) | I_cc = 0.19 | within 0.01 |
| M3 | 2-variable model, y = 1.1x (Fig 4b) | onset 0.07, Hopf 2.16 | within 0.01 and 0.02 |
| M4 | Hopf in tau_z at I_cc = 0.5 (Fig S4b) | 6.6 ms | within 0.1 ms |
| M5 | Steady / oscillating / steady (Fig 3a-c) | I_cc = -1.0 / 0.5 / 1.8 | same three behaviours |
| M6 | Periods (Fig 3f colour bar) | 629, 113, 88, 78, 74 ms at I_cc 0.197, 0.3, 0.5, 0.8, 1.2 | last four within 5%; the first is next to a divergence, so within 25% |
| M7 | Frequency range (text) | 1 to 17 Hz | max within 1 Hz of 17; min <= 1 Hz |
| M8 | Three fixed points below onset, only one stable (text) | 3 / 1 | exact, at I_cc = 0, 0.1 |
| M9 | x and y synchronous, z lags (Fig 3b) | qualitative | corr(x,y) > 0.95 and z peak after x peak |
| M10 | Averaged, un-tuned weights W_zy = -7.817, W_zz = -2.599 give no dependence of frequency or stability on I_cc (Methods) | qualitative | over the cue range 0.3 to 1.2: no change of stability, and any oscillation period varies < 5% |
| M11 | dt = 1 ms vs 0.1 ms "did not noticeably change the results" | qualitative | period change < 5% at I_cc 0.3, 0.5, 0.8, 1.2 |
| M12 | z frozen: Hopf, a saddle-node, and a stable fixed point enclosed by an unstable and a stable orbit at negative z (Fig S5) | ~ hopf z near 0; stable orbit x from ~-0.02 to ~0.29 | all three objects found |

Extra checks (not paper claims): Hopf criticality (first Lyapunov coefficient); whether the low-cue onset is a
saddle-node on an invariant circle (period ~ (I - I_c)^-1/2) or a homoclinic to a hyperbolic saddle (period ~ -log);
sensitivity of M1-M4 to the rounding of Table 1.

## B. Trained RNN (500 units, 400 E / 100 I)

| ID | Paper claim (source) | Paper value | Criterion |
|---|---|---|---|
| R1 | Trains to RMSE (Methods) | 0.13 | validation RMSE <= 0.13 |
| R2 | Keeps each trained tempo in continuation (Fig 1f) | ~ paper's own periods are long: 222 ms at 5 Hz instead of 200 | ITI falls monotonically with cue, median error over 7 tempi <= 15% |
| R3 | Interpolates and extrapolates (Fig 1f, S2 text) | oscillates for I_cc 0.18 to 0.95 | oscillates at every untrained cue in 0.2-0.8 (step 0.01), and at some cue < 0.2 and some > 0.8 |
| R4 | Group sizes at 5 Hz (text) | Tap-E 86%, Int-E 14%, Tap-I 72%, Int-I 28% | Tap majority in both E and I, and Int share larger in I than in E; numbers within 15 points for "reproduced" |
| R5 | Top 3 PCs of rates (Fig 1d) | 61% (noisy) | within 15 points |
| R6 | Trajectory circumference, mean and SD, rise with period (Fig 1e) | qualitative | Spearman(period, .) >= 0.9 for both |
| R7 | Silencing (Fig S2): without Int-E still oscillates; without Tap-E or Tap-I dies; without Int-I almost one period | qualitative | cues 0.2-1.0: Int-E silenced oscillates at >= half of cues; Tap-E and Tap-I silenced at none; Int-I silenced: period range < half of intact range |
| R8 | Steady state for low and high cue (Fig 5a) | -0.5, -0.2, 0.1 and 1.0, 1.5, 2.0 | steady at -0.5, -0.2 and at 1.5, 2.0 |
| R9 | Low-cue onset through a saddle-node with long period and large amplitude (Fig 5a, S6) | onset 0.18 | stable fixed point with a real leading eigenvalue meets a saddle at onset; amplitude at onset >= amplitude at cue 0.8 |
| R10 | High-cue end through a Hopf (Fig 5a, S6) | ~0.95 | complex pair crosses zero within 0.05 of the end of oscillation, amplitude shrinking toward it |
| R11 | Projection plane (Methods) | 2 PCs 80%, 3 PCs 85% | within 10 points |
| R12 | Group-averaged weights (Table 1 and Methods) | W_xx 8.949, W_xy -7.40, W_xz -2.952, W_yx 9.123, W_yy -7.386, W_yz -3.072, W_zx 8.935, W_zy -7.817, W_zz -2.599 | each within 25% (weights of another trained network need not match; expected to be partial) |
| R13 | Inhibitory firing order is better preserved between neighbouring tempi than excitatory (Fig S1) | qualitative | mean circular correlation of peak phase, I > E |

Controls: (C1) the untrained network at initialisation; (C2) cues far outside the training range; (C3) noise-free
circumference, because in 500 dimensions noise alone lengthens a trajectory in proportion to its duration, so R6 could be
met trivially.

## Known inconsistencies in the paper that affect reading the results

- Text calls the low-cue onset a "homoclinic bifurcation" but describes a saddle-node meeting; the usual name is SNIC.
- The steady-state cue range is given as "< 0 and > 1.1" in Results, but 0.18 to 0.95 in the Supplement.
- The input equation clips input at zero, but negative cues are analysed (Fig 5a), so the clip must be off there.
- The printed RMSE formula has no division by the number of samples.
- The 2025 Author Correction only fixes two supplementary movie links; no equation or number changes.
