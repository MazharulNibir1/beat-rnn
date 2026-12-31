# Extension A (mechanism): is the paper's explanation the one networks actually use?

Status: written 2026-12-30, before any trained network was analysed. E1 and E2 have now run (results in the project page (`docs/index.html`)); E3 and E4 are designs only.

## The gap

Zemlianova et al. explain a 500-unit network with three variables: Tap-E (x), Tap-I (y) and Int-I (z). Four
parts of that argument are not tested in the paper:

1. **Fit and test share the same kind of evidence.** The reduced model is judged on oscillation, period and
   bifurcation type. It is never asked to predict a new experiment.
2. **The slow variable is put in by hand.** Averaged weights gave no tempo control, so W_zy, W_zz and tau_z
   were set by hand (tau_z = 50 ms; the RNN's units have 10 ms). The authors "believe" that sequential Int-I
   firing supplies the missing slowness, but do not test it.
3. **The silencing test has unequal groups and removes two things at once.** Tap-E has 344 units, Int-E 56,
   Tap-I 72 and Int-I 28. "Int-E is dispensable" could partly be a size effect. Zeroing a group also removes its
   average drive as well as its rhythm.
4. **One network.** Results are shown for a single trained RNN; no seed-to-seed comparison is reported.

## Ranking

| Rank | Experiment | Gap | Training needed | Decision |
|---|---|---|---|---|
| 1 | E1. Does the Int-I sequence replace the hand-set 50 ms? | 2 | none | core |
| 2 | E2. Can the reduced model predict phase shifts it was never fitted to? | 1 | none | core |
| 3 | E3. Fair lesions, repeated across networks | 3, 4 | none beyond the seeds | core |
| 4 | E4. Remove Int-I and retrain: does it come back? | necessity | yes | **drop first** |

If time is short, drop E4, then the pathway part of E3 (E3b). E1 to E3 only simulate networks already trained.

## Shared definitions

- **Networks.** All seeds from the reproduction that reach its RMSE target, using the `matched` checkpoint. Aim for
  8 or more; 5 is the minimum. If fewer than 5 reach it, stop and ask the main session. Seeds that fail to train
  are reported, not hidden. Check `matched_at >= 0` first: for a seed that never hit the target, `matched` still
  holds the initial weights.
- **Unit of replication** is the trained network. Cues, phases and random draws are averaged within a network first.
- **Groups** follow the paper: noise-free run at cue 0.5; peak within 0.2 cycle of a tap = Tap, otherwise Int;
  membership then fixed. Sensitivity check with thresholds 0.15 and 0.25. Units that never fire are excluded
  and counted.
- **Cues.** Development: 0.5 only. Evaluation: 0.20 to 0.80 in steps of 0.05, without 0.5. No noise, no stimulus.
- **Oscillating** means, over the last 2 s of a 6 s run: at least 5 output peaks (runs are extended if the intact
  period needs it), interval CV below 5%, and output amplitude at least 10% of the intact network's at that cue.
  Other outcomes are labelled steady, irregular or diverging.
  Divergence is kept as its own label because removing inhibition from a ReLU network can cause runaway activity.
- **Period error** = |log(period / reference period)|. A non-oscillating case has no period, so it is counted in
  a separate "fraction oscillating" measure and never silently dropped.
- **Statistics.** Every network is plotted. Report the median paired effect with a 95% bootstrap interval over
  networks, plus an exact Wilcoxon signed-rank test. The two primary tests (E1a, E2 per-network model) are Holm-corrected. With 8 networks the
  smallest possible two-sided p is 0.0078; with 5 it is 0.0625, so with 5 we rely on effect sizes only. Eight out
  of eight networks agreeing only shows, at 95% confidence, that the true rate exceeds about 69%.

---

## E1. Does the Int-I sequence replace the hand-set slow time constant?

**Question.** In the RNN every unit has tau = 10 ms. Is the staggered firing of Int-I units what gives inhibition its
long duration, as the authors believe?

**Why it matters.** It decides whether tau_z = 50 ms is a fair shorthand for something real or a patch. It also
follows their own suggestion to add sequence structure to the reduced model.

### E1a. Causal test in the full RNN: collapse the sequence (primary)

While the network runs, replace each Int-I unit's rate r_j(t), in the recurrent input only, by

    r_j(t)  ->  (1 - lam) * r_j(t) + lam * (m_j / sum_k m_k) * R(t),     R(t) = sum_k r_k(t)

where m_j is the unit's mean rate over a cycle in the intact network at that cue. This keeps the group's total
output at every instant. It also keeps each unit's share of the average drive when evaluated on the intact orbit.
It removes only *which unit fires when*. Doses: lam = 0, 0.25, 0.5, 0.75, 1.

Controls:
- the same collapse on Tap-I, which has little sequence to lose;
- the same collapse on random Tap-I subsets, matched in size to Int-I where Tap-I is large enough (20 draws);
- the same collapse on random sets from all inhibitory units. *Reported, but not in the verdict*: these mix Tap-I with Int-I, so
  they scramble more timing than the target does;
- r_j replaced by r_p(j) * m_j / m_p(j), with p a fixed random permutation within Int-I: timing diversity stays, but the match between timing
  and wiring is lost;
- lam = 0 must reproduce the intact network exactly (code check).

Measures: fraction of cues oscillating, period ratio to intact, and width at half height of the Int-I current onto Tap-E.

**Hypothesis.** Full collapse of Int-I stops the oscillation or shortens the period by at least 20% (median over
cues, with a lost rhythm counted as ratio 0), more than either Tap-I control, in at least 80% of networks.
**Refuted if** the period changes by less than 10% and at least 90% of cues still oscillate, in most networks.
Anything between is reported as inconclusive.

### E1b. Constructive test: rebuild the slowness from fast parts

**The problem this version fixes.** The first draft simulated reduced models with untuned average weights and scored
their periods. The paper's Methods say those weights give no tempo control. A check on the published parameters
(`check_published_model.py`, CPU) found that they give no rhythm at all:

| Int-I weights | tau_z | Period at cue 0.3 / 0.5 / 0.8 (ms) |
|---|---|---|
| hand-tuned (paper) | 50 ms | 112 / 88 / 78 |
| hand-tuned (paper) | 10 ms | 60 / 40 / 31 |
| untuned averages | 10, 20 or 50 ms | settles to rest at all nine cues tried, 0.2 to 1.2 |

So the first draft could have failed at every K and said nothing about sequence. The table also separates two jobs:
**the weight changes create the rhythm and its tempo control; tau_z = 50 ms makes the period longer.** Sequence can
only be credited with the second. Caveat: one starting state per cue, so a coexisting rhythm is not excluded.

**A driven test was tried and rejected.** The idea was to feed the Int-I model the RNN's recorded activity and read off its effective
time constant. On planted wiring with known answers (`check_driven_test.py`) it returned about 2 to 14 ms *whatever the wiring*,
including wiring with real firing sequences. This is close to built in: averaging units that each have tau = 10 ms gives a group with
about 10 ms. It would have returned "refuted" almost regardless of the truth. It is reported as a description only, with no verdict.

**The test: closed loop, with equal tuning for everyone (secondary).** Every model runs by itself, every tau is 10 ms, and every
model may adjust the same two numbers the authors adjusted: one multiplier on all Tap-I-to-Int-I weights and one on all
Int-I-to-Int-I weights, shared by all K groups. Same grid for all (0.2 to 1.2, 21 x 21; the authors' changes equal 0.51 and 0.38),
same fitting cues (0.3, 0.5, 0.7), scored on the other cues.
- *Models*: Int-I split by peak phase into K = 1, 2, 4, 8 groups; the same split at random (20 draws, the key control); a Tap split (the
  extra variables go to Tap-I). Untuned versions are reported too.
- *Score*: mean over cues of min(|log period ratio|, log 2), with log 2 for a cue that does not oscillate.
- *Contrast*: score of random minus phase split at K = 4.

| Positive control | Must show | If it fails |
|---|---|---|
| G1 published model, Table 1 | period falls at least 20% from cue 0.3 to 0.8 | the pipeline stops |
| G4 per network: one group, same two multipliers, *tau_z also free* (10 to 200 ms) | oscillates at 80% or more of test cues, median period error at most 25% | E1b is uninformative for that network |

**Verdict per network, fixed now, checked in this order**

| Verdict | Pattern |
|---|---|
| Uninformative | G4 fails, or Int-I has fewer than 8 units |
| Refuted: no slowness needed | K = 1 at 10 ms already has a score within 25% error |
| Support | phase split at K = 4 has at most half the random split's score |
| Refuted: order adds nothing | the two differ by less than 10% |
| Inconclusive | anything else |

An overall verdict needs at least 80% of all networks, with failed and uninformative ones counted in the denominator.

**Known limit of E1b.** On a planted network where E1a correctly finds that order matters, a coarse-grid smoke run of E1b returned
"two multipliers suffice". We have not shown that E1b can return "support", so an E1b refutation alone does not count against the
sequence idea when E1a supports it.

**Reading E1a and E1b together.** E1a shows whether the rhythm's speed *depends* on order. E1b shows whether ordered fast groups are
*enough* to give that speed. "The sequence does the job of the 50 ms constant" needs both. If only E1a supports, order matters but not as
a simple substitute for a slow variable.

**Can E1a give each answer?** Yes, on small planted networks built from the published model: ratio 1.00 (refuted) when Int-I fires in
sequence but order cannot matter; 0.87 (inconclusive), 0.74 and 0.67 (support) as order matters more.

**A real rival.** The paper offers two sources of slowness: the sequence, and the "ghost" of the saddle-node, which
slows the orbit near the low-cue edge. If the ghost dominates, collapse should matter little at low cue, where
periods are longest. We therefore report the effect against cue (secondary).

**Compute (estimate, not measured).** E1a: about 13 cues x 60 conditions x 8 networks x 6,000 steps; minutes to
tens of minutes on the A100. E1b: about 100,000
small ODE runs per network, vectorised on the GPU; about 2 minutes per network.
**Main risk.** Averaging loses weight structure inside each group, so models may fail for reasons unrelated to sequence. Equal
tuning for all models and the positive controls mark uninformative cases, and E1a does not use averaged models at all.
**A null teaches us** which kind of patch tau_z = 50 is: covering a delay that comes from elsewhere, such as recurrent
slowing in the E-I subnetwork, or covering no real delay in Int-I at all.

---

## E2. Can the reduced model predict phase shifts it was never fitted to?

**Question.** Push one population briefly at a given point in the cycle. Does the reduced model say how much
earlier or later the full RNN's next beats will come?

**Why it matters.** Many models can match a period. A phase response curve (PRC) tests the flow around the cycle,
for each population separately. It is also measurable in animals by brief stimulation.

**Method.**
1. *Freeze predictions first.* For each network, compute PRCs from the reduced models and save them with a file hash
   and timestamp before running any perturbed RNN.
   - **Published model**: Table 1, unchanged.
   - **Per-network model**: averaged weights, with tau_z, W_zy and W_zz fitted to that network's *periods at the
     seven trained cues only*. Phase-shift data are never used.
   - **Gate**: the per-network model must oscillate at all seven trained cues with median period error of at most 25%. Otherwise E2
     is uninformative for that network's model, and only the published model is scored. E3b uses the same gate.
2. *Measure in the RNN.* Add a one-step kick, equal for all units of one group (Tap-E, Tap-I or Int-I), at 40
   phases. Size: 5% of the group's peak-to-trough mean activity, both signs. Check linearity at 2.5%; 25% is a secondary
   large-kick test. Shift = displacement of the output against the unkicked run after at least 10 cycles, in cycles, read
   from the phase of the first harmonic over ten late cycles (more precise than single peak times).
3. *Compare at matched position* in the oscillatory range, s = (cue - onset) / (offset - onset), at s = 0.3, 0.5
   and 0.7, because the two models have different ranges. s = 0.1 and 0.9 are exploratory. Phase zero is the Tap-E
   peak in both, with no free alignment.
4. *Cross-check* small-kick PRCs with the adjoint method: propagate the transposed Jacobian backward along the orbit.

**Measure.** Cosine similarity of the two curves for each group and s, then the median over the nine cases. Cosine
ignores overall gain, so the gain ratio is reported next to it.

**Baselines.**
- a single best-fitting sinusoid. It is fitted to the RNN's own PRC, so it is deliberately advantaged;
- the reduced model's PRC for the *wrong* group;
- the reduced PRC circularly shifted by every phase (is the timing right, or only the shape?);
- the mean PRC of the other trained networks, a practical ceiling.

**Hypothesis (primary: per-network model).** Median cosine is at least 0.8 and beats the wrong-group and median-shift baselines
in at least 80% of networks. Beating the sinusoid is a stronger, secondary claim.
**Refuted if** median cosine is below 0.5, or it does not beat the wrong-group baseline. Between 0.5 and 0.8 is partial.

**Secondary.** Textbook normal forms give a one-signed PRC near a saddle-node on an invariant circle and a two-signed
one near a Hopf point. We will plot the negative-lobe fraction against s, but **will not use sign as proof of
bifurcation type**: the rule is asymptotic and depends on kick direction, and Zhu (2021) argues that smooth planar systems can only
have type II curves. The prediction being tested is the computed curve.

**Compute (estimate).** 5 positions x 3 groups x 40 phases x 6 kicks = 3,600 runs per network, about 6,000 steps;
roughly 5 to 20 minutes in total. The reproduction's `BatchedRNN` stores the full history, which would need over
100 GB here, so we need a small streaming simulator, tested against it on short runs.
**Main risk.** A strongly amplifying E-I pair may leave the linear range at 5%. The 2.5% check decides; if it fails,
halve the kick on the development cue until linear, and log the change.
**A null teaches us** that matching periods and bifurcations does not make a reduced model a valid causal model.

---

## E3. Fair lesions, repeated across networks

**Question.** Are Tap-E, Tap-I and Int-I necessary *because of their role*, and does this hold in every network?

### E3a. Group lesions with matched controls (primary)

Two manipulations:
- **Zero**: rate set to 0, as in the paper. Removes both average drive and rhythm.
- **Freeze**: rate held at its cycle mean for that cue. Removes only the rhythm. This zero/freeze pair follows
  Yamaguti & Nakamura (2026); we did not invent it.

Both act on recurrent output only. The readout is scored twice: as is, and from intact-unit mean activity, so
that a lesion of the readout is not mistaken for a loss of rhythm.

Lesion sizes: n = 14, 28, 56 where the group allows, plus the full group. For each: 20 random subsets of the target
group, and as controls
- 20 random subsets of the *same sign and size* from the rest of the population;
- 20 further subsets matched on total mean outgoing current (within 10%), since busy units matter more than count.
  If no such match exists for a group, say so rather than loosen the rule.

**Measure.** Necessity index = (cues lost after the group lesion) - (cues lost after current-matched lesion), as a
fraction of cues that oscillated before the lesion.

**Hypothesis (primary: Int-I, freeze, n = 28 or the full group if smaller).** The index is at least 0.3 in at least
80% of networks. **Refuted if** the median index is below 0.1.
**Second prediction, on Int-E.** If Int-E is dispensable because of its role, 56 Tap-E units should hurt more than
56 Int-E units. If they are equally harmless, the paper's contrast is explained by group size.

### E3b. Can the reduced model predict which connections matter?

Freeze, one at a time, each of the nine currents between Tap-E, Tap-I and Int-I at its cycle mean, in the RNN and
in the per-network reduced model from E2. Reduced predictions are frozen first. Score: agreement on "still
oscillates", and rank correlation of period change where both do. Baselines: predicting the commoner outcome, and
ranking pathways by the size of their mean current. **Refuted if** the model does not beat both baselines.

### E3c. Do networks converge on one mechanism?

For each network record: onset type, offset type, whether Int-I exists, its share of I units, and the four-group
freeze/zero outcome pattern. Bifurcation type comes from fixed points and eigenvalues of the full RNN: a real
eigenvalue reaching zero at onset, a complex pair crossing at offset. To separate a saddle-node on the cycle from a
true homoclinic to a saddle, compare period fits: power law with exponent -1/2 versus logarithmic divergence.
The paper calls the onset "homoclinic" but describes a saddle-node on the cycle.

**Hypothesis.** At least 80% of networks share onset type, offset type and lesion pattern. **Refuted if** fewer than
60% share all three. Controls: untrained networks at initialisation, and, as a floor for the pattern match, lesion patterns with
group labels shuffled. All networks share one architecture, task and optimiser, so agreement would show convergence *within
this setup*, not a universal mechanism.

**Compute (estimate).** E3a: about 4 groups x 4 sizes x 60 subsets x 2 manipulations x 12 cues = 23,000 runs per
network; 1 to 2 hours for 8 networks. Cut draws from 20 to 10 if the smoke test is slower. E3b, E3c: under 30 minutes.
**Main risk.** Zeroing inhibition gives runaway activity in all conditions, which says little about rhythm. This is why the
primary test is freeze.
**A null teaches us** either that rhythm is spread across inhibitory units, so three clean populations are a
convenient description, or that networks solve the task in different ways.

---

## E4 (drop first). Remove Int-I and retrain: does it come back?

**Question.** E1 to E3 ask what a *finished* network needs. Is an inter-tap inhibitory group needed for *any* solution?
**Method.** Permanently delete Int-I units and retrain with the original recipe for a fixed budget (25% of the original
updates). Controls: delete the same number of Tap-I units; delete current-matched random I units. Regroup by phase after
retraining. 5 or more networks, 3 conditions.
**Hypothesis.** All conditions recover the target RMSE, and the Int-I share of remaining I units returns to at least
half its original value. **Refuted if** networks recover with Int-I share below a quarter of the original: then the motif is not needed.
If they do not recover, the test is inconclusive, since the budget may be too small.
**Compute.** About 15 retrainings at a quarter length. Cost depends on the reproduction's training time, unknown now.
**Why last.** It is the only one needing training, and "recovered without it" is ambiguous when phase groups are
defined by a threshold.

---

## Implementation notes for Phase 2

- Order: smoke test on one network, E1, E2, E3, then E4 only if approved. One GPU job at a time under the lock.
- Write one streaming simulator with hooks for clamping, collapse, kicks and per-pathway freezing. Import weights with
  `beatrnn.model.effective`. Test: matches `BatchedRNN` with hooks off; lam = 0 and zero-size kicks change nothing;
  the collapse preserves summed group output; the E2 adjoint matches direct small kicks in the reduced model.
- Do not use `add_input_noise` at negative cues: it clips input at zero.

## Prior work found

Short search, not exhaustive. "Abstract only" means we did not read the full text.

| Work | What it covers | How we differ |
|---|---|---|
| [Zemlianova et al. 2024](https://doi.org/10.1038/s41598-024-77849-x) | The target paper, including whole-group silencing (Fig S2) | Matched controls, freezing, several seeds, held-out predictions |
| [Yamaguti & Nakamura 2026](https://arxiv.org/abs/2605.14388) (read through a web-page summary) | 20 RNNs switching between theta, alpha, beta and gamma; zero versus freeze with size-matched random subsets; mechanisms vary across training runs. Cites the target paper | **Closest to E3.** No E/I constraint, PRC or population reduction reported. Makes our E3c hypothesis a real gamble |
| [Marraffa et al. 2025](https://arxiv.org/html/2510.13519v1) (partly read) | Data-driven reduction of RNNs, including a sine generator with input-set frequency | Fits a reduced flow; does not test circuit populations or phase shifts |
| [Maheswaranathan et al. 2019](https://arxiv.org/abs/1907.08549) (abstract and search summary) | Fixed-point topology is often shared across RNNs, geometry less so | Basis for E3c; ours is an E/I beat task with causal signatures |
| [Dubreuil et al. 2022](https://doi.org/10.1038/s41593-022-01088-4) (abstract only) | Population structure in low-rank RNNs, reduced to effective circuits | Related logic; not about rhythm |
| [Zhou et al. 2023](https://www.nature.com/articles/s41562-023-01592-y.pdf) (search summary) | Timing RNNs whose sequences rely mostly on inhibitory connections | Supports E1's premise for intervals, not beats |
| [Dumont et al. 2021](https://arxiv.org/abs/2102.09409) (abstract only) | Adjoint PRCs for whole spiking networks | Method precedent for E2 |
| [Brown, Moehlis & Holmes 2004](https://doi.org/10.1162/089976604322860668) (search summary) | Phase reduction near common bifurcations | Theory background for E2 |
| [Hesse et al. 2017](https://arxiv.org/abs/1606.07398) (search summary) | PRC symmetry breaks where a saddle-node cycle becomes homoclinic | Why onset type matters in E2, E3c |
| [Zhu 2021](https://arxiv.org/abs/2104.04212) (abstract only) | Argues that smooth planar systems can only have type II PRCs | Why we do not use sign as proof |
| [PRCs in a modular-arithmetic RNN](https://arxiv.org/pdf/2310.07908) (search summary) | Measures PRCs in a trained RNN | PRCs in RNNs are **not new**; testing a circuit reduction with them is our angle |

We found no prior work in our search that (a) collapses an inhibitory sequence while keeping its total output to
test a hand-set time constant, or (b) tests this reduced beat model with phase shifts. That is not a claim of novelty.

## Changes after seeing data

Results and their reading are in the project page (`docs/index.html`); figures are in `figures/`. Entries below are not in time order.

- **2026-12-30 05:38 UTC, POST HOC input-noise check, defined before it was run.** Every E1 and E2 run so far was noise-free. In training, noisy input was clipped at zero, so the
  silent pulse channel had a mean of about 0.018. Our runs left this out.
  - *Mean input* (`check_mean_input.py`): this mean, times each unit's pulse weight, is added to the unit's bias. The existing code then runs unchanged, with groups, unit shares and
    intact periods recomputed. Repeated: E1a and the ordered/random grouping test (planned and corrected groups), and E2 (planned groups).
  - *Full training noise* (`check_full_noise.py`): input and unit noise, corrected groups only. The planned rhythm rule (interval CV below 5%) cannot be used with noise. Instead a rhythm counts as kept if
    the output SD is at least 10% of the intact network's, and the share of output power within 15% of its spectral peak is at least half of the intact network's, under the same noise. The same rule is applied
    to clean and mean-input runs, to separate the effect of the rule from the effect of the noise.
  - *Outcome*: corrected-group and grouping results held; the planned-group E1a weakened. Numbers are in the project page (`docs/index.html`) and `results_noise_check/summary.json` (`noise_check_summary.py`).
  - Planned verdicts do not change.

- **Gate failures in E1b and E2 (12 of 12): checked for a bug, none found.** Positive control G1 passed (period falls 30%). Our averages match the
  reproduction's own function to rounding. On a planted network, where averaging is valid, the same code finds rhythms in 650 of 726 settings
  (`check_gate_failure.py`). Rerunning the exact planned E2 grid (5,292 settings per network, `check_planned_grid.py`) found none with a rhythm at all seven tempos and
  none within a factor of 2 of the right period. In networks 0 and 1 a few settings have a rhythm at up to three tempos, at least 2.7 times too slow; the capped score treats
  these like "no rhythm". Regrouping did not help: the gates failed in 12 of 12 again.
- **Flaw in the planned E1a.** The "size-matched" Tap-I control was not matched. We expected Int-I to be the smaller group, but it had 62 to 79 units against 18 to 37, so
  the control was Tap-I itself. The verdict rule was left as it was. The regrouped run has a true size match.
- **`explore_order.py` (exploratory)** was first written after seeing the planned E1a, then extended to the whole inhibitory population before the regrouped run.

No threshold, gate or verdict rule of the planned tests was changed.

- **2026-12-30 02:54 UTC, POST HOC sensitivity check, defined before it was run.** The reproduction found (`checks/grouping_and_scale.py`) that in our
  networks the output peaks before the units do, so the paper's cut-off (0.2 cycle from the *output* peak) splits single clusters. The planned "Int-I" was 63 to 81% of active
  inhibitory units, not a late minority as in the paper (28%).
  - *New groups*: phase measured from the peak of the **mean excitatory rate** at cue 0.5, same cut-off of 0.2; sensitivity 0.15 and 0.25.
  - *Repeated unchanged with these groups*: E1a, E1b, and E2 (predictions frozen again, in a separate folder, before any push). Same rules, gates and
    seeds. Verdicts are labelled post hoc and do not replace the planned ones.
  - *Size matching*: Tap-I is now the larger group, so the existing rule draws Tap-I subsets of exactly Int-I's size.
  - *Too small*: a network with fewer than 8 units in Tap-I or Int-I is reported as "too few units" and stays in the denominator.
  - *Gate question*: if the grouping caused the 12 of 12 gate failures, the gates should now pass in at least some networks.
  - *Check without any cut-off* (`explore_order.py`, set "allI"): the whole active inhibitory population is averaged within 1, 2, 4 or 8 groups, formed by firing
    order or at random.

## Changes before any data

- **2026-12-30, E1b redesigned.** Reason: an internal review noted that untuned average weights lose tempo
  control. Confirmed in the paper's Methods and by a CPU check on published parameters. Period scoring of untuned models was
  replaced as the primary test by the driven test; equal two-number tuning, positive controls and a verdict table were added.
  The primary contrast (phase versus random split, K = 4) stays, but its measure is now lag error, not period error.
- **2026-12-30, driven test removed from the verdict** (it had been the primary test since the previous entry). Reason: on planted wiring it could
  not return "support". E1a becomes the primary test, and the equal-tuning closed-loop test is E1b.
- **2026-12-30, E1a control changed.** Random sets from all inhibitory units mix Tap-I with Int-I and would have biased the test
  against support. Size-matched Tap-I subsets replace them in the verdict.
- **2026-12-30, E1a permutation control** swaps only units with a mean rate above 5% of the group mean at that cue, because rescaling a nearly silent
  unit would create huge rates.
- **2026-12-30, E2 details.** Shift read from the first harmonic. If 5% and 2.5% kicks differ by over 10%, 2.5% is used if it agrees with
  1.25%; otherwise 1.25% is used and the network is flagged as not linear.
- **2026-12-30, E2 and E3b.** Added a gate, because their per-network models start from the same average weights.
- **What we had seen:** simulations of the published reduced model and of small planted networks only.
  All changes above were made before any trained network was analysed.
