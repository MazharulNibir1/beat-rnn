# How an RNN keeps a beat: reproduction of Zemlianova, Bose & Rinzel (2024)

**Project page:** https://MazharulNibir1.github.io/beat-rnn/ (interactive summary of the paper, the reproduction and the extension experiments).

Independent reimplementation of *Dynamical mechanisms of how an RNN keeps a beat, uncovered with a low-dimensional
reduced model*, Scientific Reports 14:26388. The authors' code is "available on reasonable request" only, so nothing here
is copied from it. Claims and pass/fail criteria were written before running anything: see [TARGETS.md](TARGETS.md).

**Status: complete.** The main results use 12 networks trained with Adam. With the paper's own optimiser (SGD), none of our 5 networks
learned the task.

## The paper in plain language

**Question.** You can keep tapping a beat after the music stops. What kind of circuit can hold a tempo by itself, and
change it smoothly?

**Step 1: train a network.** 500 rate units (400 excitatory, 100 inhibitory) receive short pulses at 2-8 Hz for one second,
plus a constant "context cue" `I_cc` whose height encodes tempo (0.2 for 2 Hz, 0.8 for 8 Hz). The output must be a sinusoid
that peaks on every pulse and carries on for a second after the pulses stop. Output peaks are the model's "taps".
The network is not entrained: after the pulses stop, it has to generate the rhythm, with the cue as a speed knob.

**Step 2: look inside.** Most excitatory and inhibitory units peak near the tap (Tap-E, Tap-I). A minority of inhibitory
units peak between taps (Int-I). Silencing the few inter-tap excitatory units does not stop the rhythm, so they are dropped.

**Step 3: shrink it.** One variable per remaining group gives three equations: x (Tap-E), y (Tap-I), z (Int-I).

**Step 4: explain the rhythm.** x and y rise together because excitation recruits its own balancing inhibition. That also
drives z, which is slower. When z is large it shuts x and y down; z then decays, x and y escape, and the cycle repeats.
The cue moves the system through three regimes:

| cue | regime | why |
|---|---|---|
| low (below 0.19) | silent, but excitable | a stable resting state sits next to a saddle point |
| middle | rhythm; higher cue means faster | the resting state has vanished, but its "ghost" slows the passage. Just above onset the period is very long |
| high (above 1.57) | steady firing | the rhythm shrinks to nothing at a Hopf bifurcation |

**Step 5: check back.** The full network should show the same two transitions, and the authors report that it does.

### Three points worth being able to defend

1. **"Homoclinic" here means a saddle-node on the cycle.** The text describes a node and a saddle merging at onset. That is
   usually called a SNIC (saddle-node on invariant circle). It matters because the period then grows as
   (I - I_c)^(-1/2), not logarithmically as for a homoclinic orbit to an ordinary saddle. `results/reduced.json` tests both.
2. **The reduced model is not simply derived from the network.** Two weights (W_zy, W_zz) and the time constant tau_z were
   set by hand, because the averaged weights alone do not give the cue-dependent rhythm (claim M10).
3. **tau_z = 50 ms has no counterpart in the network**, where every unit has 10 ms. The authors read it as a stand-in for the
   drawn-out sequential firing of Int-I units. That is an interpretation, not a derivation.

## Architecture and equations, mapped to code

| Paper | Equation | Code |
|---|---|---|
| Eq 5 | tau x' = -x + W r + W_cc I_cc + W_stim I_stim + b + sqrt(2 tau sigma^2) noise | `beatrnn/model.py`: `BatchedRNN.forward`, `_loop_forward`; continuation only: `beatrnn/analysis.py`: `simulate` |
| Eq 6 | o = W_out r + b_out | end of `BatchedRNN.forward` |
| Eq 7 | r = max(0, x) | `_loop_forward` |
| Dale's law, no self-connections | W = relu(mask * W_raw) * sign(presynaptic unit) | `effective`, `connectivity_mask` |
| Input step with noise | max(0, I + noise) | `add_input_noise` |
| Task: pulses, cue, target | Methods | `beatrnn/task.py`: `make_batch` |
| Clipped SGD, vanishing-gradient term | Methods, via Song et al. 2016 | `loss_and_grads`, `beatrnn/train.py`: `Optimizer` |
| Eqs 1-4 | reduced model | `beatrnn/reduced.py`: `Params` (Table 1), `ReducedModel.rhs`, `F` |
| y = 1.1x | two-variable model | `ReducedModel(dim=2)` |
| Fig 3e, 4b, S4, S5 (XPPAUT in the paper) | continuation, folds, Hopf points | `continuation`, `bifurcations`, `lyapunov`, `tau_z_hopf`, `experiments.frozen_z` |
| Fig 2a, S2 | groups, silencing | `analysis.groups`, `simulate(silence=...)` |
| Fig 5 | plane and vector field | `projection_plane`, `flow_field` |
| extra | exact fixed points of the full network | `analysis.fixed_points` |

Two parts go beyond the paper's own tools:

- **Exact fixed points of the 500-unit network.** With rectified units the network is linear for any fixed set of active
  units, so each fixed point solves a linear system. We iterate on the active set until it stops changing, then read stability
  from the eigenvalues. The paper inferred fixed points from two-dimensional flow maps, where a slow spot can be a projection
  artefact.
- **Rounding check.** Table 1 is printed to three decimals (c_x = 0.007 is one significant digit). We resample every entry
  inside its rounding interval to see how far that alone moves the bifurcation points.

## How to run

```bash
python run_all.py --smoke     # quick check of every stage; writes to smoke_output/, numbers are NOT results
python run_all.py             # everything: results/ and figures/
python run_all.py --stages analyse report      # reuse saved networks

# tests write temporary files; if /tmp is small, set TMPDIR to a folder with space
python -m venv --system-site-packages .venv && .venv/bin/pip install "pytest>=8,<9"   # once; pytest is not in the base image
.venv/bin/python -m pytest tests
```

The post-hoc checks are separate and need the trained networks: `python checks/grouping_and_scale.py`, then
`python checks/regrouped.py`.

Configs are in `configs/`: `train_adam.json`, `train_sgd.json`, `analysis.json`, `reduced.json`, `train_smoke.json`.
A full run needs about 13 GB of GPU memory and 1.5 GB of RAM. Interrupted training and analysis continue where they stopped.
`--runs train_adam` limits a stage to one training config; `--workers 3` runs the ODE stage in three processes.
Seeds fix the initial weights and data order; GPU arithmetic is not guaranteed to be bit-reproducible, so expect small differences.
Training and network analysis run on the GPU, the 2-3 variable ODE analysis on the CPU.

**Reading a checkpoint.** Always use `beatrnn.train.load_networks(path, "matched")`. "Matched" is each seed's weights when
its validation error first reached the paper's 0.13. Seeds that never got there are left out and listed in
`info["failed_seeds"]`; their slot in the file is NaN, so they cannot be mistaken for trained networks.

## Results

Criteria come from TARGETS.md and were not changed. Full tables with notes: `results/verdict_reduced.md` and
`results/verdict_train_adam_matched.md`. Ranges are median [min, max] over 12 networks. All 12 seeds reached the target error.

### Reduced model: 9 of 12 reproduced, 3 partial

| ID | Claim | Paper | Ours | Status |
|---|---|---|---|---|
| M1 | Hopf point, 3 variables | 1.57 | 1.581 | reproduced |
| M2 | Onset of rhythm, 3 variables | 0.19 | 0.190 | reproduced |
| M3 | Onset and Hopf, 2 variables | 0.07, 2.16 | 0.069, 2.164 | reproduced |
| M4 | Hopf in tau_z | 6.6 ms | 6.55 ms | reproduced |
| M5 | Steady / rhythm / steady at cue -1, 0.5, 1.8 | yes | yes | reproduced |
| M6 | Periods at cue 0.197, 0.3, 0.5, 0.8, 1.2 (ms) | 629, 113, 88, 78, 74 | 265, 112, 88, 78, 74 | partial |
| M7 | Frequency range | 1 to 17 Hz | 0.7 to 18.7 Hz | partial |
| M8 | Three fixed points below onset, one stable | yes | yes | reproduced |
| M9 | x and y together, z later | yes | correlation 0.999, z 7 ms later | reproduced |
| M10 | Averaged weights before hand tuning: no cue dependence | yes | yes; in fact no rhythm at all | reproduced |
| M11 | Step 1 vs 0.1 ms makes no noticeable difference | yes | period changes 3.4-5.5% | partial |
| M12 | Frozen z: Hopf, saddle-node, nested cycles | yes | yes | reproduced |

- **M6:** 0.197 lies just above the onset, where the period runs to infinity. Small parameter differences matter a lot there, and
  Table 1 is rounded. Resampling the rounded digits moves the 3-variable onset between 0.11 and 0.30 (95% of 200 draws) and the
  Hopf point between 1.34 and 1.74. Close agreement on M1-M4 therefore says our equations are right, not that the values are precise.
- **M7:** the top frequency depends on how close to the Hopf point one looks. The Hopf frequency itself is 19.1 Hz.
- **M11:** our bound was 5%; the change is 5.5% at cue 1.2.
- **Type of onset (our addition):** within 0.01 of onset, a (I - I_c)^(-1/2) law fits the period better (R^2 0.9998) than a
  logarithmic one (0.930). That supports calling it a SNIC.

### Trained networks: 6 of 13 reproduced, 1 partial, 6 not reproduced

| ID | Claim | Paper | Ours | Status | Why it differs |
|---|---|---|---|---|---|
| R1 | Validation error | 0.13 | 12 of 12 reach it | reproduced | |
| R2 | Keeps the seven tempi | 222 ms at 5 Hz (target 200) | median error 0.7% | reproduced | |
| R3 | Works between and beyond trained cues | 0.18 to 0.95 | 0.16 to 1.04 | reproduced | |
| R4 | Tap-E, Int-E, Tap-I, Int-I | 86, 14, 72, 28% | 82, 18, 23, 77% | not reproduced | definition of "tap", see below |
| R5 | Variance in 3 PCs of the rates | 61% | 99% | not reproduced | real difference; cause unknown |
| R6 | Trajectory length, mean and SD, grows with period | yes | 11 of 12 | reproduced | noise adds about half the length at 2 Hz; it also holds without noise |
| R7 | Silencing | only Int-E is dispensable; without Int-I one period | rhythm stops without Int-I in 12 of 12 | not reproduced | partly definition, partly real |
| R8 | Steady at low and high cue | yes | 12 of 12 | reproduced | |
| R9 | Onset through a saddle-node | 0.18 | saddle-node in 10 of 12, at about 0.16 | partial | criterion too strict: amplitude part fails in all 12 |
| R10 | High-cue end through a Hopf | ~0.95 | 10 of 12, at about 1.04 | reproduced | |
| R11 | Variance in the Fig 5 plane, 2 and 3 PCs | 80, 85% | 94, 96% | not reproduced | real difference: our networks are lower-dimensional |
| R12 | Group-averaged weights | W_xx 8.95, W_xy -7.40, ... | W_xx 1.01, W_xy -0.45, ... | not reproduced | real difference: same signs, much weaker recurrence |
| R13 | Firing order steadier in I than E | yes | reversed (0.980 vs 0.996) | not reproduced | our measure was unsuitable, see below |

Control: none of the 12 networks oscillates before training.

**Scoring correction.** R7 was first scored "partial". The code accepted "no rhythm at all" as a narrow range of periods. The
paper says a rhythm survives without Int-I, and our rule is that an undefined measure counts as not met, so R7 is now "not reproduced".

### What the post-hoc checks show

These were done after seeing the results (`checks/`). They explain the verdicts and do not change them.

- **No timing bug.** Tap times recomputed independently agree to 1 ms, the output rebuilt from saved activity matches, and weights
  recomputed with plain loops match.
- **"Tap" groups depend on the reference (R4, R7).** In our networks the output peaks 0.10-0.21 of a cycle *before* the average
  excitatory unit. The paper's 0.2 cut-off then slices through the middle of one cluster. "Int-E" is just the late edge of the
  main excitatory group: where it has more than five units, all of them peak between 0.2 and 0.35.
- **Measured from the excitatory peak instead,** with the same 0.2 cut-off, the shares are about 95, 5, 75, 25%, close to the paper.
  Silencing Int-E then leaves the rhythm in at least 81% of cues in all 12 networks, and silencing Tap-E or Tap-I stops it in all
  12, as in the paper. Silencing Int-I still stops it in all 12, which the paper did not see. That difference is real.
- **Firing order (R13).** The paper compares rank positions on noisy trials; we compared peak phases without noise. With a rank
  measure on noisy cycles, inhibitory units shift less than excitatory ones in 12 of 12 networks (0.16 vs 0.22 of the population
  size), as the paper says.
- **Weights (R12).** All excitatory input to an excitatory unit sums to only 1.2-1.3 in our networks, against 8.9 from Tap-E
  alone in the paper. No regrouping can close that gap.
- **Dimensionality (R5, R11).** Per-unit normalisation gives 92-94% for R5, still far above 61%.
- **Two resting states at low cue.** At cue -0.5, -0.2 and 0, every one of our 12 networks has two stable
  fixed points: a quiet one and a second one with sustained output. With the mean pulse input added this is 11, 12 and 12 networks.
  The paper describes a single global attractor there.

**Adam or SGD? Still open.** We also trained 5 networks with the paper's stated optimiser (SGD, learning rate 0.01, clipped gradients) for
40,000 iterations, ten times the Adam run. None learned the task:

| | Start | 250 | 5,000 | 40,000 iterations |
|---|---|---|---|---|
| Validation RMSE, median of 5 | 0.475 | 0.347 | 0.334 | 0.331 |

A constant output scores 0.354 and the target is 0.13 (`figures/training_curves.png`). So under SGD, R1 is not reproduced (0 of 5) and
**R2 to R13 were not testable**. They are not 12 further failures, and the verdicts above are unchanged.

- **What this shows:** we could not train the network with the stated optimiser and our reading of the unstated settings.
- **What it does not show:** that the paper's training fails. It ran for 72 hours and the paper gives no iteration count. One unstated
  setting could matter, such as the baseline input, gradient indexing, regulariser weight or mix of trials.
- **So** we cannot say whether Adam causes the real differences (R5, R11, R12, Int-I silencing). The stopping point, or the paper showing
  one network, could also explain them.

### Second condition: noise-free runs with the mean pulse input added

**The issue.** Training clips noisy input at zero, so even a silent pulse channel has a mean of 0.018. Setting the noise to zero
removes it. The networks were trained with that small constant input, and the slow end of their range depends on it.

**What the paper does.** It sets the noise to zero, as our main analysis does: "RNN trajectories are simulated without noise
(sigma_in = 0.0, sigma_rec = 0.0) only during the continuation phase" (Methods, "Computation of RNN unit dynamics", Figure 2
panels a, c). For Fig 5 it says only "noise-free". So the original verdicts follow the paper and stay as they are.

**What we repeated.** R3, R4, R7-R13 and the noise-free controls (C1, C3) use noise-free runs. R1, R2, R5 and R6 use noisy runs, which
already contain the mean. Scripts: `checks/pulse_mean.py`, `pulse_mean_states.py`, `quiet_node.py`; table:
`checks/pulse_mean/verdict_pulse_mean.md`.

| | Zero input (main, as in the paper) | Mean input added |
|---|---|---|
| Noise-free tempo within 10% | 76 of 84 (all misses at 2 Hz) | 84 of 84 |
| R3 oscillating range (median) | 0.16 to 1.04, reproduced | 0.125 to 1.02, reproduced |
| R9 saddle-node at onset | 10 of 12 (not 5, 7), partial | 7 of 12 (not 0, 5, 7, 10, 11), partial |
| **R10 Hopf at the fast end** | 10 of 12 (not 3, 8), **reproduced** | 8 of 12 (not 2, 3, 6, 8), **partial** |
| R4, R7, R11, R12, R13 | not reproduced | not reproduced |
| R8 steady at low and high cue | 12 of 12, reproduced | 12 of 12, reproduced |
| Rhythm without Int-I | 0 of 12 | 0 of 12 |
| Regrouped silencing (post hoc) | as described above | same pattern (no Int-E: rhythm at 76% of cues or more) |

Only R10 changes status. It misses because the steady state becomes stable more than 0.05 before the beat disappears. The change
of stability is still through a complex pair in 12 of 12, in both conditions.

**The onset story is weaker than R9's unchanged status suggests (post hoc).** Following the quiet state on its own, in steps of 0.01:

| | Zero input | Mean input added |
|---|---|---|
| Quiet state ends at a saddle-node | 12 of 12, near cue 0.15 | 12 of 12, near cue 0.11 |
| The beat range starts exactly there | 9 of 12 | 3 of 12 |
| Period 0.01 above that point | 796 to 2438 ms | 412 to 657 ms in 7 networks, no beat yet in 5 |

**A finer test gives a sharper answer (post hoc).** Extension B's onset test locates the onset by bisection and follows the period down to
0.00001 above it. "The paper's route" means a resting state below the onset and a period that diverges as the cue approaches it.

| Networks at first RMSE 0.13 | Zero input | Mean input added |
|---|---|---|
| These 12 networks | **9 of 12** (seeds 1-5, 8-11) | **0 of 12** |
| Extension B's 8 networks, trained with a different recipe | 6 of 8 (planned analysis) | 8 of 8 |

- **Zero input:** in the nine, the period climbs to 8-15 seconds, following an inverse square root. These are the same nine as in the
  0.01-step table. Seeds 6 and 7 are undetermined, and for seed 0 the test did not find a true onset (it beats on both sides).
- **Mean added:** the period at onset is 397-672 ms and does not diverge. The three "exact" starts in the 0.01-step table (4, 8, 9)
  were coincidences of the coarse grid. The beat grows out of, or appears next to, the *steady-output* state, not the quiet one.
- **So:** the saddle-node is robust in our networks, but slow beats being born from it is not. A constant input of 0.018 removes that
  route in this set and not in extension B's. The two recipes differ in several settings, so we cannot say which one matters.
- R9 stays "partial", as scored. The reduced model is unaffected.

Details: `checks/lead_onset/ONSET_SUMMARY.md`.

**Two different "two-state" results.**
- *Two stable steady states at low cue* (quiet, and steady output) survive: at cue -0.5, -0.2 and 0 they are present in 12, 12, 12
  networks with zero input and 11, 12, 12 with the mean.
- *A stable steady state and a beat at the same cue* also survives: at low cue in 11 networks with zero input and 9 with the mean, in a
  narrow band of cues; near the fast end in 11 and 10. In networks where the band is a single 0.01 step, it could be a
  grid effect.

### Exploratory: why do some networks tolerate losing the Int-I firing order?

**Superseded.** Extension A repeated its test with groups defined from the excitatory peak. The difference between networks then mostly disappeared:
all 12 lose the rhythm at most tempos. The split described below came mainly from where the grouping cut-off fell, so don't use it as
evidence that networks find different mechanisms. The section is kept as a record of the investigation.

Extension A removes the Int-I firing order at four strengths. Seeds 4, 7 and 11 keep their rhythm, and seed 3 is unclear.
We compared 21 measures in 12 networks, so treat this as a lead, not a finding.

- **Seeds 4, 7, 11** have weak inhibition among Int-I units (W_zz about -0.5; most disrupted networks have -0.7 to -1.0). Across all 12 networks,
  weaker W_zz goes with more tolerance (Spearman 0.90, p = 0.0001 uncorrected). Seed 6, with an equally weak W_zz, is disrupted
  only at full strength.
- **The catch:** W_zz depends on the grouping. Tolerance also tracks how late units peak relative to the output (0.63 and 0.66),
  which decides where the cut-off falls. Repeat it with groups defined from the excitatory peak before building on it.
- **Seed 3** has the earliest-firing units (inhibitory mean at 0.19, almost on the cut-off). Its main inhibitory cluster is split
  between Tap-I and Int-I, so collapsing either one stops the rhythm. "Unclear" is probably a grouping artefact.

### What you can safely claim

- "I reimplemented the reduced model from the published table and recovered its bifurcation points to within 0.015."
- "In 12 of 12 networks trained from scratch, tempo is set by the cue, including tempi never trained."
- "In all 12, exact fixed-point analysis of the full 500 units shows the quiet state ending at a saddle-node, and the fast end losing
  stability through a complex pair. That holds with and without the small mean input present in training."
- "Analysed without noise, as the paper does it, 9 of my 12 networks start slow beats by the paper's route. Adding the small constant input
  that noise leaves in training makes it 0 of 12, but does not remove it in a second set of 8. The route can be learned, but it is fragile."
  (Use 0 of 12 here. The "3 of 12" in the 0.01-step table came from a coarse sweep; the finer onset test replaces it.)
- "The paper's unit groups depend on what you call the tap. I found that by checking a failed replication."

Avoid: "slow beats in my networks arise from the saddle-node" (depends on the input convention), "I reproduced the paper's network" (weights, dimensionality and Int-I silencing differ), "I used the authors' training
method" (Adam, not SGD), and "the onset is homoclinic" without explaining SNIC.

## Deviations and assumptions

| What | Paper | Here | Why |
|---|---|---|---|
| Optimiser | clipped SGD, learning rate 0.01, 72 h | main run: Adam, 0.001; second run: the paper's SGD | SGD did not learn the task: RMSE 0.331 after 40,000 iterations, 0 of 5 networks reached 0.13 |
| Which network is analysed | one, at RMSE 0.13 | several seeds, each at first RMSE <= 0.13 | matches the paper's stopping point and shows spread |
| Unstated training settings | "defaults as in Song et al." | batch 20, gradient norm clipped at 1, lambda_Omega 2, spectral radius 1.5, gamma-distributed weights, trained initial state 0.1, read from pycog's source | the paper points there |
| Baseline input | pycog default 0.2; the paper's equation has none | none | followed the paper |
| Vanishing-gradient term | pycog | same formula, but pairs dL/dx(t+1) with the slope at x(t), the correct chain rule; pycog's indexing appears to use the slope at x(t+1) | our reading of the Theano code |
| Target phase | cos(2 pi t / period) | t measured from stimulus onset | text says peaks align with tones |
| RMSE | printed without a mean | root of the mean over unmasked time | as in pycog; 0.13 is not plausible as an unnormalised sum |
| Negative cues | input clip at 0 would erase them | no clip in noise-free analysis | Fig 5a uses I_cc = -0.5 |
| Tap detection, "oscillating" | not specified | smoothed peak finding; noise-free output swing over 0.02 that does not decay | `analysis.tap_times`, `rhythm` |
| Silencing | not specified | rates of the group held at 0, including to the readout | |
| "Normalized for each unit" before PCA | not specified | z-score | |
| Units that never fire | not mentioned | reported separately, left out of group percentages | they have no peak time |
| Matrix precision | not specified | TF32 for training, full precision for analysis | speed; compared in the tests |

## Limitations

- Paper values marked "~" in TARGETS.md were read from figures by eye.
- We cannot compare with the authors' actual network, only with statements about it. A different trained network may solve
  the task differently, and disagreement on group sizes or weights is not by itself evidence against the paper.
- Rectified units make the full network piecewise linear: eigenvalues jump when a unit switches on or off, so its "saddle-node"
  and "Hopf" points are the non-smooth analogues of the textbook ones.
- The model does not learn the tempo-to-cue map, and it does not correct phase errors. The paper says the first explicitly.

## Possible extensions (not built)

1. **Is the slow variable really sequential firing?** Remove the spread of Int-I peak times while keeping its mean drive. If the
   authors' interpretation of tau_z is right, long periods should disappear first.
2. **Is the mechanism forced by the task or by the set-up?** Count how many seeds show the saddle-node/Hopf pair when Dale's law,
   the target waveform or the cue is changed.
3. **A test for experiments.** Near a saddle-node onset, period variability should grow sharply as tempo slows; near a Hopf it
   should not. Predict the coefficient of variation from the reduced model with noise and compare with published tapping data.

## Sources

- Paper (open access, CC BY-NC-ND 4.0): https://www.nature.com/articles/s41598-024-77849-x
- Table 1: https://www.nature.com/articles/s41598-024-77849-x/tables/1
- Supplementary Material 1: https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-024-77849-x/MediaObjects/41598_2024_77849_MOESM1_ESM.pdf
- Author Correction, 10 April 2025 (two movie links only): https://doi.org/10.1038/s41598-025-97359-8
- pycog, MIT licence, commit 5398bb3, consulted for defaults, not executed: https://github.com/xjwanglab/pycog
  (Song, Yang & Wang 2016, PLoS Comput Biol)
- Vanishing-gradient term: Pascanu, Mikolov & Bengio 2013, ICML
- First Lyapunov coefficient: Kuznetsov, Elements of Applied Bifurcation Theory (formula written from the standard
  result as remembered, not looked up; its sign is checked against simulation in `tests/test_reduced.py`)

Downloads are kept in `reference/` for checking. The paper's licence does not allow sharing adapted versions of it.


## Licence

Code is released under the MIT licence (see `LICENSE`). The papers are not included; see the links above.
