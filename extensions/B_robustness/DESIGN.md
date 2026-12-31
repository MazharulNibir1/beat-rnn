# Extension B (robustness and enhancement): how general is the beat-keeping solution?

Status: Phase 1 design, written 2026-12-30, before any trained network existed; E1 revised the same day after review, still before
any data. No experiment has been run. The only computation so far is CPU checks of the algebra and the planned tests on toy
systems (`check_horn_algebra.py`, `check_onset_test.py`, `check_ringing_test.py`).

## Ranking

| Rank | Experiment | Training | Decision |
|---|---|---|---|
| 1 | E1. A HORN on the task: which route to a slow beat does training use? (flagship candidate) | yes, most of the compute | core |
| 2 | E2. Does the network listen to the beat? Separate the pulses from the cue, then fix the training | 2 further trainings | core |
| 3 | E3. Close the loop: let the network find its own tempo cue | none | **drop first** |

If compute is short, shrink E1 as listed under its arms. HORN, HORN-v and the EI-RNN reference are the minimum; below that E1 loses its question.

## Is the flagship idea strong enough?

**As "does a HORN keep a beat better?", it is weak.** Its units already oscillate, so success is unsurprising.

**As a question about mechanism, it is good.** The paper's RNN starts to oscillate when a resting state and a saddle merge. A HORN without
position feedback cannot do that (below). Adding the feedback `v` from the published equation removes the bar. So we can ask
which route training uses when both are open, and what happens when one is closed.

---

## E1. Beat-keeping with a HORN: which route to a slow beat?

### What is known, and what we add

HORN update (Effenberger et al., Methods), step 1, constant cue u:

    y' = y + alpha * tanh( (W y + v x) / sqrt(n) + W_in u + b ) - 2 gamma y - omega^2 x,      x' = x + y'

**Known, from their SI Appendix, for one unit.** Without `v` and with constant input there is one fixed point, with Jacobian determinant omega^2 (Eqs. 31-33).
It loses stability by a Hopf bifurcation, and a stronger input raises the feedback this needs (Eq. 34). With `v` and no input there is a pitchfork
at v_c = omega^2 / alpha (section 3B). With `v` *and* constant input it becomes a saddle-node (cusp, section 4A). Our cue is a constant
input, so the saddle-node is the relevant case here, not the pitchfork.

**What we add: the coupled network, and its use for beat-keeping.** At any fixed point y = 0, so the recurrent term W y vanishes. Each unit then rests
as if alone:

    omega_i^2 x_i = alpha_i tanh( v_i x_i / sqrt(n) + input_i )

- **v = 0:** exactly one resting state per cue, for any W. Resting states cannot merge, so the paper's low-cue onset is impossible.
- **With v:** the network determinant is the product of (omega_i^2 - alpha_i g_i v_i / sqrt(n)), with g_i = sech^2 of unit i's input.
  It can reach zero only if some v_i >= v_c,i = sqrt(n) omega_i^2 / alpha_i. This is the SI's threshold, with the network's 1/sqrt(n) scaling.
- **Tempo can still change with v = 0.** The cue sets the slope of tanh, and so the effective coupling. In a hand-made pair of 4 Hz units with
  opposite-sign coupling, raising the coupling from 0 to 0.05 splits the modes to 1.7 and 9.6 Hz.

This is a short step from the SI, and is presented as such. Limits: it covers fixed points only. A cycle can also be born with another cycle, or end on
a saddle that survives.

### Is `v` the right switch? (review point 3)
Yes, as the **main** comparison: it is in the published equation, HORN with v = 0 is nested inside it, and every resting state can be found exactly,
one unit at a time. But it is not enough alone, so we keep position coupling too:

- With `v`, units are still independent at rest. A merger is a one-unit event, and nothing at rest pushes that unit back. The
  resting state can vanish while the beat starts at a *finite* period, with hysteresis. **Fixed points merging does not prove
  the paper's onset;** the period law is needed as well.
- With position coupling, units interact at rest, as in the RNN. A hand-built pair of such units reproduces the paper's
  full sequence: three fixed points become one, a slow large beat appears, and it shrinks away at high cue.

So if HORN-v avoids the merging route, HORN-pos tells us whether training avoids it, or whether `v` is a poor way to offer it.

### Arms

| Arm | What it is | Why |
|---|---|---|
| EI-RNN | The paper's network, from the reproduction | reference |
| **HORN** | 500 units, v = 0, omega fixed, spread log-uniformly over 1-16 Hz, one alpha and gamma | **main**: merging route closed |
| **HORN-v** | the same, with one trainable v per unit | **main**: merging route open |
| tanh-RNN | 500 leaky units, tau 10 ms, no E/I rule | separates "oscillators" from "no E/I signs, no ReLU" |
| HORN-pos | coupled through x instead of y | the route offered in the RNN's way |
| HORN-norec | W = 0 and v = 0, trained | how far can ringing and a bank get? |
| HORN-1freq | v = 0, all omega = 4 Hz | a bank is impossible; can tempo still change? |

**Core set, fixed before the first training job: EI-RNN, HORN, HORN-v.** It answers H1a, H1b and H1c by itself. Extra arms are added in this
order if time allows: tanh-RNN, HORN-pos, HORN-norec, HORN-1freq, then HORN and HORN-v at n = 250. H1d needs HORN-1freq; without it, H1d is
"not testable". The user has since said not to cut anything for time, so all arms are queued.

**Starting v.** We train v / v_c, drawn uniformly from 0 to 2. About half the units therefore start above their threshold. Starting at 0 would confuse
"training did not choose it" with "training never got there". Every v_i / v_c,i is reported before and after training.

**Size.** EI-RNN and HORN both have 252,001 trainable values; HORN-v has 500 more (0.2%). A HORN has two state variables per unit, so HORN at n = 250 is a
sensitivity check. **Tuning.** Same budget per arm: 12 random settings x 2 tuning seeds x 30% of updates, chosen on validation RMSE. RNN arms: learning rate,
clip, initial spectral radius, and (EI-RNN only) the reproduction's regulariser on or off. HORN arms: learning rate, clip, alpha, gamma (gamma at least 3e-4 per ms). The reproduction's EI-RNN
setting is always one of the 12. Final seeds are new. **Seeds.** 8 per arm, all reported, including failures.

### "Fair" has two meanings, so we compare twice
1. *Equal budget*: best validation checkpoint. For accuracy.
2. *Equal error*: first checkpoint at RMSE 0.13. For mechanism, so better training is not mistaken for better design. Check `matched_at >= 0`.

### Test 1. Is it a real beat, or slow ringing? (review point 2)
Length alone cannot settle this. In toy HORNs, a unit network with gamma = 1e-5 kept 62% of its amplitude after 50 s with no rhythm of its own. So we use:
1. **Different starts** (main evidence): scale the distance from rest by 0.25, 0.5, 1, 2, 4 and run 50 s, as long as the paper's own runs. The *spread left* is the SD of
   log amplitude at the end over that at the start. Ringing keeps it at 1; a stable cycle takes it to 0.
2. **Growth at rest** (v = 0 arms): if the single resting state has spectral radius above 1, activity cannot die away from a typical start, at any run length. tanh
   and damping keep it bounded, so something must persist. This needs no long run.
3. **Zero recurrence**: set W = 0 (and v = 0) in every trained network. If the beat survives unchanged, recurrence was not making it.

| Label (per seed and cue) | Rule |
|---|---|
| self-sustained | amplitude at 50 s >= 10% of its value at 1-2 s, spread left <= 0.1, interval CV < 5% |
| ringing | spread left >= 0.8, or amplitude < 10% |
| undecided | anything else: extend to 200 s, then report as undecided |

If small starts die and large ones agree, rest and beat coexist: labelled "self-sustained, bistable".
*Toy check* (`check_ringing_test.py`): spread left at 50 s was 1.00 for three decaying networks and 0.00 for a clearly self-sustained one. A very weakly
self-sustained one (growth 1e-4 per ms) still showed 0.35 at 50 s, so it is undecided, not misjudged; the growth-at-rest check identified it.

### Test 2. How does the beat begin at low cue? (review point 1)
The reviewer is right. A logarithmically diverging period has a shallow log-log slope: -0.10 in our simulated example, inside the old +/-0.15 band. The slope rule is
withdrawn. We now need **two kinds of evidence**.

**(a) Which law fits the period?** With d = distance from the onset cue, compare
finite: a + b d or a + b sqrt(d); logarithmic: a - b ln d; inverse square root: a + b / sqrt(d).
- Noise-free, float64, 5 cues per decade from d = 1e-5 to 1e-2 (16 cues). Onset by bisection; every fit may shift d slightly, because the onset is uncertain.
- The winner needs a relative error at most half the runner-up's; otherwise **undetermined**.
- If the period changes by under 3% over the range, it is called finite, meaning only "no divergence above 3% seen".
- Two estimates of each period must agree within 0.3%, or no label is given.

**(b) What do the fixed points do?** HORN and HORN-v: solve exactly, unit by unit. Other arms: Newton from many starts, followed as the cue moves. The leading
eigenvalue is tracked in the full state space.

| Period law | Fixed points at onset | Verdict |
|---|---|---|
| inverse square root | stable point and saddle merge, eigenvalue reaches 1 | the paper's route (SNIC) |
| logarithmic | a saddle survives | homoclinic |
| finite | complex pair crosses | Hopf |
| finite | nothing changes, or a merger off the cycle | cycle born another way |
| logarithmic, **EI-RNN only** | stable point and saddle merge | the paper's route, non-smooth version |
| any other pair, or undetermined | | **unresolved**, reported as such |

*Why the EI-RNN row.* Its units are rectified, so the network is piecewise linear. When two resting states merge at a kink (x' = |x| + d) the time
to pass is 2 ln((1 + d)/d): logarithmic, not inverse square root. A true merger in the paper's own network can therefore look "logarithmic" very close to
onset, so for this arm the fixed points decide. The tanh-RNN is smooth and should show the textbook law, which is why it is the first extra arm.

Cues are swept up and down, because a beat can outlast the point where rest becomes stable. In one simulated HORN unit rest turned stable at cue 0.881 but the beat lasted to
0.924, so the start and end of the beat must not be read off eigenvalues alone.

**Synthetic check of (a)** (`check_onset_test.py`, CPU, known answers):

| System | Truth | Period error 0.1% | 0.3% | 1% |
|---|---|---|---|---|
| Hand-built HORN pair, position coupled | inverse sqrt | 100% right | 100% | 100% |
| Cycle ending on a surviving saddle | logarithmic | 100% | 100% | 100% |
| HORN unit, two damping levels | finite | 100% | 100% | 100% |
| Two cycles born together | finite | 100% | 44% | 14% |

In these systems every miss was "undetermined", never a wrong law. In 200 draws per case of idealised curves, inverse square root was always found from
d = 1e-5. **Known blind spot:** a logarithmic term supplying only 2% of the period at d = 1e-2 was labelled finite; at 5% it was found with 0.1% error, but was undetermined with 1%.
With cues only down to 1e-4, 5% was found about half the time. So the test needs noise-free runs and cues down to 1e-5. We will not run it on noisy data.
These are toy systems; a 500-unit network may be messier.

### Other measures
- **Bank index**: activity-weighted mean log omega per cue, regressed on log output frequency (1 = bank, 0 = none).
- **Tempo curve**: period for cues 0.0 to 1.2, step 0.01, up and down.
- **Accuracy**: test RMSE; median |period error| at trained and at untrained in-range cues.
- **v knock-out**: set v = 0 in trained HORN-v and repeat Test 2. Exploratory.
- **High-cue end**: SI Eq. 34 suggests a strong cue ends a HORN's beat through a Hopf point, as in the RNN. Exploratory.
- **Noise**: period error and interval CV against state noise at 0 to 50% of each network's RMS state. Exploratory.

### Hypotheses
| ID | Prediction | Refuted if |
|---|---|---|
| H1a (primary) | HORN's beat is self-sustained at all 7 trained cues in >= 6 of 8 seeds | ringing at most cues in >= 5 of 8 seeds |
| H1b (primary) | **Given the choice, training does not use the merging route:** <= 2 of 8 HORN-v seeds are SNIC | >= 5 of 8 HORN-v seeds are SNIC |
| H1c (secondary) | HORN's period is finite at onset in >= 6 of 8 seeds | logarithmic in >= 5 of 8 |
| H1d (secondary) | Tempo is tuned, not picked: bank index < 0.5, and HORN-1freq has median period error <= 15% | index > 0.8, or HORN-1freq fails while HORN succeeds |

Results between the two columns are reported as mixed, with the full count of verdicts. H1b is read next to EI-RNN and HORN-pos: if neither shows SNIC in
most seeds, we cannot say HORN-v *avoided* it. A seed that oscillates at every cue, or is unresolved, counts for neither side; if more than 3 of 8 are, the
hypothesis is "not testable". "HORN with v = 0 has no merger" is algebra and serves only as a code check.

**Statistics.** The seed is the unit. Counts with exact 95% binomial intervals; 6 of 8 only shows a true rate above about 35%, so we claim patterns, not
frequencies. Accuracy: median difference with bootstrap interval. Holm correction over the two primary tests.

**Compute, measured** (GPU smoke job, while sharing the GPU): 0.56 s per update for EI-RNN, 0.65 HORN, 0.63 HORN-v, 0.32 tanh-RNN, 0.53 HORN-pos, for 8 networks.
That gives about 5 hours of job time for the core set and about 11 for everything, less where jobs run side by side. This is above the 10-hour gate below and was reported.

**Compute, as first estimated.** The reproduction's planned Adam recipe is 4,000 updates, not the 10,000 we first assumed. Our guess is 20-50 GPU-minutes per arm
including tuning, so 3-6 hours for all arms and the n = 250 check, plus 1-2 hours for long runs and onset searches: **about 4-8 GPU-hours** (was 10-15). HORN and HORN-v plus
the EI-RNN reference alone: about 2-4 hours. If the checked reproduction falls back to its 40,000-update SGD recipe, expect up to ten times more training. **Gate:** time 100 updates; above 10 hours,
report before starting. This needs a fast hand-written HORN backward pass.

**Main risks.** HORN may not train over 2,100 steps with light damping. Many verdicts may be unresolved. EI-RNN may not show the paper's onset, which removes the reference.
Omega covering the target tempi may hand HORN the answer; HORN-1freq is the check.

### Implementation choices (fixed before training)
- **Optimiser.** Adam for every arm, from the confirmed reproduction recipe: batch 20 per seed, 4,000 updates, TF32 products in training.
  This is a deviation: the paper used SGD at 0.01 for 72 hours. Tuning runs use 1,200 updates. The n = 250 checks reuse the n = 500 setting. Setting 0 is always the source's own default.
- **HORN readout** acts on x divided by each unit's resonant amplitude, alpha / (2 gamma omega), because raw x differs by orders of magnitude between slow and fast units.
- **HORN-pos** couples through omega x, which has the same scale as y.
- **HORN state noise** gives y a passive SD of 1% of its resonant amplitude. The RNNs use the paper's 0.01.
- **"Oscillating"**: output swing at least 0.02, no more than 10% decay between halves of the record, interval CV under 5%.
- **Onset** is the lowest cue of the unbroken beating range that contains the trained cues, searched down to -0.5.
- **Merger** is called only if the followed resting state vanishes within 0.001 of the onset cue *and* the network then starts to beat from there.
- **Which networks.** Main results use weights at the first RMSE of 0.13; seeds that never reach it are excluded and counted. The same
  analysis on each seed's best checkpoint is secondary, and is the main one only if fewer than 5 of 8 seeds in a core arm reach 0.13.
- **Not implemented for now:** v knock-out and the noise sweep (both exploratory).

**A null teaches us.** If HORN-v does use the merging route, the task favours it across unit types, which strengthens the paper. If HORN only rings, a 1 s
continuation is too short to demonstrate beat *keeping*.

---

## E2. Does the network listen to the beat?

### The gap
In this task the cue switches on at the same instant as the first pulse, and the target's phase is counted from that instant. The
cue therefore gives both tempo *and* starting phase, and later pulses add nothing the network needs. The paper says the pulses
"provided the network with information about phase"; the training does not force this, and we found no test of it in the paper or supplement.
If the network ignores the pulses, it is a **tempo-controlled clock**, not yet a synchroniser. The paper itself says the
network "is adaptive and not based on entrainment", so this sharpens their claim rather than overturning it.

### E2a. Test the paper's network (no training)
On all reproduction seeds, during the synchronisation phase:
1. **Lead test** (primary): cue comes on first; pulses start after a random delay of 0 to 1 period (100 delays per tempo).
   Does the output line up with the cue or with the pulses?
2. **Phase-shift test**: move all pulses from the 4th onward by -20% to +20% of a period.
   Correction gain = shift of the output at the end of the pulses / shift of the pulses. 0 = ignores, 1 = fully follows.
3. **No pulses**; **one missing pulse**; **jittered pulses** (SD 5% and 10% of a period).
4. **Conflict**: cue says one tempo, pulses another (+/-10%).

**H2a.** Median gain < 0.2 across tempi in at least 80% of seeds, and output phase follows the cue. **Refuted if** median gain >= 0.5.
Between is partial listening. Either way it is an informative answer.
Control: scale pulse size x0, x1, x3. If gain rises with size, the pathway exists but is weak.

### E2b. Fix the training
Retrain the same EI-RNN with two changes: a random lead between cue and first pulse, and a phase shift of up to +/-25% at a random
pulse in half the trials. The target follows the pulses. Loss is ignored from cue onset to one period after the first
pulse, and for one period after a shift, because the answer is unknowable there. Everything else is unchanged.
The comparison is a network trained on the original task with the same budget; a third arm uses the lead only.
8 seeds per arm; the control arm reuses E1's EI-RNN if the settings are identical.

**H2b (primary).** On held-out shift sizes and leads, median gain rises by at least 0.4 over the control, while period error in continuation
worsens by no more than 5 percentage points. **Refuted if** the gain rises by less than 0.2, or tempo-keeping pays more than that.
Secondary: robustness to missing and jittered pulses, and whether tempo is still set by the cue alone.

Ommi et al. (2026) report human-like error correction in an RNN trained by reinforcement with pulses as input. That makes E2 a
question about this task's design, not about what RNNs can do.

**Human comparison (qualitative only).** In musically trained people, the phase correction response grew as the interval rose
from 300 to 1200 ms (Repp 2008). Our tempi are 125-500 ms, so only 2 and 3 Hz overlap. We will ask whether gain rises with
period, as an exploratory check, and will not claim a match to human values.

**Compute (rough guess).** E2a: minutes. E2b: two trainings, about 2 GPU-hours.
**Main risk.** Shift-trained networks may need longer to train; report learning curves and call it "not converged" if so.
**A null teaches us**: if the original network already corrects phase (H2a refuted), small state noise during training was
enough to make pulses useful, and the paper's wording is right. We would then drop E2b's "fix" framing.

---

## E3 (drop first). Close the loop

**Question.** The paper assumes an error-correcting process sets the cue but leaves it "not explicitly modeled". Can a simple rule supply
it, and does the network's own dynamics limit it at slow tempi?

**Method.** Keep the trained RNN fixed. At each output tap k, update the cue from quantities a listener could observe:

    log I <- log I + k_T * (T_out - IOI) / IOI

T_out is the last tap interval, IOI the last pulse interval. A phase term is added only as a secondary version, on E2b networks,
because it needs a pulse-aligned output. Tests: start from a wrong cue; tempo steps of +/-10, 20 and 30%; a slow drift in the
network's bias that changes its natural period.

**Baselines.** (a) Nominal cue 100/IOI, the paper's mapping. (b) **Calibrated lookup**: the cue read from that network's
own measured period-cue curve. This is a strong baseline and should do as well when nothing drifts.

**A prediction with teeth.** Let E = -d log T / d log I, the tempo's sensitivity to the cue. The error is multiplied each step by
about (1 - k_T E), so the loop is stable only if k_T < 2/E. Near a saddle-node onset E grows without bound, so one
fixed gain that works at 5 Hz should overshoot or oscillate at very slow tempi.

**H3a (primary).** Measured critical gain is within 25% of 2/E for at least 5 of 7 tempi in most seeds.
**Refuted if** the rank correlation between measured and predicted is below 0.5, or the median error exceeds 50%.
**H3b.** Under drift, the loop's final period error is at most half that of the calibrated lookup.
**Refuted if** it is no better. We expect no gain without drift, and will say so.

Resynchronisation times for speeding up and slowing down are exploratory. Musicians followed a gradually slowing metronome better
than a speeding one (Loehr et al. 2011), but the task and tempi differ, so direction only.

**Compute.** Under 1 hour, no training. **Main risk.** One-tap measurement delay lowers the critical gain; if a settling period
is used between updates, it is stated. **A null teaches us** that slow transients in the RNN, not the static tempo curve, limit adaptation.
**Why last.** The controller idea is established (Bose 2019, Egger 2020). Only the gain limit and the RNN application are ours.

---

## Considered and rejected
- **Non-isochronous rhythms.** One scalar cue cannot specify a pattern, so it needs a new input, target and
  analysis. The paper names it as future work. Too large to do well here.
- **Matching human timing variability.** The model's noise is a free setting, so agreement could be dialled in, and most human data are
  slower than 2 Hz.
- **Out-of-range tempi alone.** Already in the paper (Fig 1f); kept as an E1 measure.
- **"Which architecture is best?" benchmark.** Many shallow comparisons and no mechanism.

## Overlap with extension A
A measures group-specific kicks and the original RNN's bifurcations. Here, E2 perturbs the *stimulus*, and the EI-RNN's onset is measured
only as E1's reference. A fits the same growth laws. We should use one shared analysis, or at least check that both give the same label on the same networks.

## Phase 2 order
1. Wait for the reproduction check; read its final recipe. 2. Unit tests: HORN step equals the authors' `HORN` class; hand-written
gradient equals autograd; the fixed-point results hold; the onset and ringing checks pass on the final code. 3. E2a (cheap, and it may change how we describe the task).
4. Timing gate, E1 tuning, E1 finals. 5. E2b. 6. E3. Long runs need a streaming simulator: `BatchedRNN` stores the
full history. Negative cues must skip `add_input_noise`, which clips at zero.

## Prior work found
Short search, not exhaustive. "Abstract" and "search summary" mean we did not read the full text.

| Work | What it covers | How we differ |
|---|---|---|
| [Zemlianova et al. 2024](https://doi.org/10.1038/s41598-024-77849-x) (read) | The target paper | - |
| [Effenberger et al. 2025](https://doi.org/10.1073/pnas.2412830122), with SI Appendix sections 3 and 4 (relevant parts read) | HORN on digits, speech and Mackey-Glass prediction. **The SI already analyses the fixed points of one unit**: one fixed point and Hopf without v, pitchfork at v_c = omega^2/alpha, saddle-node with constant input | We extend this to the coupled network, and use it to ask how a trained HORN keeps a beat |
| [Carvalho et al. 2025](https://arxiv.org/abs/2509.04064) (search summary) | Four-node analog HORN on sequential MNIST | Different aim |
| [coRNN, Rusch & Mishra](https://arxiv.org/abs/2010.00951) (search summary) | Earlier oscillator RNN for long sequences | HORNs are **not** the first oscillator RNN |
| [Yamaguti & Nakamura 2026](https://arxiv.org/abs/2605.14388) (abstract page) | 20 leaky RNNs switching between four rhythm bands; several mechanisms | Discrete bands, no oscillator units or metronome |
| [Pals et al. 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10868787/) (search summary) | Limit cycles in RNNs trained on working memory | Method background |
| [Beiran et al. 2023](https://doi.org/10.1016/j.neuron.2022.12.016) (search summary) | Constant cues let timing RNNs extrapolate | Intervals, not beats; background for out-of-range tests |
| [Bose, Byrne & Rinzel 2019](https://doi.org/10.1371/journal.pcbi.1006450) (parts read) | Beat generator with period and phase correction; predicts different recovery times for faster and slower tempi | **Closest to E3**; a hand-built model, not a trained RNN |
| [Egger, Le & Jazayeri 2020](https://doi.org/10.1038/s41467-020-16999-8) (parts read) | Circuit that adjusts its input from timing error; does synchronisation-continuation | **Closest to E3** |
| [Ommi, Yousefabadi & Cannon 2026](https://doi.org/10.1038/s44271-026-00529-1) (abstract) | RNN trained by reinforcement on metronome cues; corrects tapping errors like humans; continues without cues untrained | **Closest to E2.** So trained RNNs *can* listen to pulses. We ask whether this paper's supervised, cue-driven network does |
| [Dotov et al. 2026](https://doi.org/10.1111/nyas.70259) (abstract) | Monkey premotor activity while attending, then tapping; attending looks consistent with resonance | Biological motive for comparing resonance with network cycles |
| [Ommi 2024, MSc thesis](https://macsphere.mcmaster.ca/handle/11375/30414) (search summary; PDF refused access) | LSTM trained by reinforcement learning to synchronise, tested with perturbations | Earlier version of the above, by the same first author |
| [Repp 2008](https://doi.org/10.3200/jmbr.40.5.363-367) (abstract) | Phase correction grows from 300 to 1200 ms | Source of the human comparison |
| [Repp, Keller & Jacoby 2012](https://doi.org/10.1016/j.actpsy.2011.11.002) (abstract) | Correction estimates depend on the method, 400-1300 ms | Why we compare direction, not values |
| [Loehr, Large & Palmer 2011](https://doi.org/10.1037/a0023102) (abstract) | Musicians follow slowing better than speeding | E3, direction only |

We found no prior work in our search that (a) trains a HORN on synchronisation-continuation, or (b) tests whether this
paper's RNN uses its pulses. We also found no source stating the network version of the SI's fixed-point result, but it follows in
one step, so we do not present it as a discovery. None of this is a claim of novelty.

## Changes made BEFORE any data (2026-12-30, after an internal review)

| Point raised | Our check | Change |
|---|---|---|
| Slope band accepts a logarithmic period | Correct: -0.10 in a simulated case | Slope rule withdrawn. Growth laws compared directly, plus fixed points; tested on synthetic systems |
| 20 s may not separate a cycle from ringing | Correct. 50 s is not decisive either: a toy network with no rhythm of its own kept 62% | Starts of five sizes, growth at rest, zero-recurrence control, 50 s runs |
| Make `v` a main comparison | Agreed for the main comparison. We disagree that it should *replace* position coupling: with `v` units stay independent at rest, so a merger need not lie on the beat's cycle | HORN vs HORN-v is main; HORN-pos kept as a control |
| Credit the SI | Correct; we had missed it. With a cue on, the relevant SI case is the saddle-node (4A), not the pitchfork (3B) | Credited; our part limited to the network and the beat task |

Also changed: H1b is now about which route HORN-v uses (the old version was partly settled by algebra); the noise hypothesis became exploratory;
gamma has a lower limit; the compute estimate fell from 10-15 to 4-8 GPU-hours, mainly because the reproduction plans 4,000 updates.

Added while writing the code, also before any training: the core set and order of extras; the EI-RNN row for non-smooth mergers; the implementation choices listed under E1.

## Changes after seeing data
Logged 30 December 2026, after the planned E1 results for the core set (`results/summary.md`). **No hypothesis, threshold or planned verdict was changed.** Added, all post hoc:

| Addition | Why | Code |
|---|---|---|
| Tempo-keeping: trials within 10% of the requested period, up to 50 s | "Self-sustained" did not require the requested tempo | `posthoc/tempo_hold.py`; cross-checks `results/lead_check/` |
| State of the network on both sides of each reported onset | All 8 HORN onsets were "unresolved" with no resting state below | `posthoc/edges.py` |
| Wider EI-RNN onset search, with resting states found by simulation | Two onsets sat on the 0.01 sweep grid | `posthoc/ei_onset.py` |
| Tempo-keeping and onsets repeated with the training input | The planned noise-free tests removed a constant input present throughout training (flaw 5) | `posthoc/tempo_input.py`, `posthoc/onset_mean_input.py`, `results/lead_check/horn_noise_check*.py` |

**Flaws found in the planned analysis**
1. The onset search takes its lower bracket from a sweep with 10 s records after 20 s of settling. If that sweep mislabels a cue, because the beat is slower than about 3 s or still settling, the
   finer search finds a beat everywhere and returns the grid value. This affected all 8 HORNs, HORN-v seed 104, and EI-RNN seeds 100, 103 and 107.
2. The search assumed silence below the onset. A HORN with v = 0 has no silent side in the range searched, so H1c could not test what it was meant to.
3. When a resting state disappears within 0.001 *below* the onset, the "does it beat from there" check runs slightly *above* the onset, where a beat is expected anyway. The EI-RNN merger calls were therefore rechecked by simulation; all six stand.
4. `err_trained` and `err_untrained` start from the cue 0.5 beat, which matters when several rhythms coexist.
5. **Noise-free tests changed the input level.** Input noise is clipped at zero, so the silent pulse channel has a mean of 0.018 in training (s / sqrt(2 pi), s = sqrt(20) x 0.01). Noise-free runs drop it.
   EI-RNN depends on it at slow tempi: 42 of 56 trials on tempo without it, 55 with the mean alone, 56 with full training noise. Its SNIC count goes from 6 to 8 of 8 when the mean is restored.
   That rise does not generalise: the same code on the reproduction's 12 networks gives 9 of 12 without the mean and 0 of 12 with it (`checks/lead_onset/ONSET_SUMMARY.md`), so H1b's EI-RNN reference depends on training settings and input.
   HORN and HORN-v change little. EI-RNN's H1a count (5 of 8) is affected too. We should have tested the training condition before writing that EI-RNN was "off target"; the reproduction's result exposed it.

**Queued jobs use the same code and the same noise-free condition.** Results reported by `ZB_95_report_all` (best checkpoints and extra types) need both the edge checks and a second run with the training input
before they are quoted. The queued code was not changed.
