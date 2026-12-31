# Tempo-keeping confirmation: fixed plan

Written 30 December 2026, about 13:10 UTC, **before any of the new networks exists**. Code: `confirm_tempo.py`, `confirm_stats.py`. Later changes go
in the log at the end, with the reason.

## Question
In E1 we noticed, after the fact, that networks differ in how long they keep the *requested* tempo. Trials on tempo at 45-50 s with training noise, of 56:

| | matched checkpoint | best checkpoint |
|---|---|---|
| EI-RNN | 56 | 56 |
| HORN | 17 | 47 |
| HORN-v | 33 | 29 |

Does this hold in **new** networks? E1's networks are not reused or pooled.

## 1. Networks
- Types: EI-RNN (the paper's), HORN (no position feedback), HORN-v (trainable position feedback).
- **16 per type**, seeds 2001-2008 and 2011-2018, trained in two batches of 8, as E1's batch was. The code refuses to train if a seed appears in any training log, resume file or config in this paper's folder.
- E1's final settings, no new tuning: Adam, 4,000 updates, batch 20 per network, 500 units, validation every 50 updates.
  - EI-RNN: learning rate 0.002934, clip 3, initial spectral radius 1.5, no regulariser.
  - HORN and HORN-v: learning rate 0.009356, clip 1, alpha 0.04, gamma 0.01.
- Every network stays in the analysis. One that fails to train scores zero for each trial.

## 2. Primary measure
**Checkpoint: best** (lowest validation RMSE in 4,000 updates). **Condition: full training noise.**
- *On tempo*: the main period lies within 10% of the requested one (100 / cue ms). The main period is the highest peak of the Hann-windowed spectrum (1.2-20 Hz) of the output from
  **45 to 50 s after the pulses end**. An output swing below 0.02, or a non-finite output, counts as **not** on tempo. This is the definition from `posthoc/tempo_hold.py`.
- *Trial*: cue plus one second of pulses, starting at time 0, then cue only.
- *Score of a network*: share of its 35 trials (7 trained tempi x **5 noise repeats**) on tempo.

**Why "best" is primary.** The two checkpoints gave different pictures of the HORN, so the choice decides what is tested. At "matched" (first RMSE 0.13) the HORNs had trained for 300-350
updates and the EI-RNNs for 750-1,000, so a difference there may only mean "stopped too early". "Best" gives every type the same training budget and is the harder test for our claim: E1's HORN gap
is 9 trials there and 39 at "matched". The choice was made knowing both E1 results. E1's own planned analysis used "matched".

## 3. Secondary, reported without verdicts
Matched checkpoint; the mean of the clipped noise only; noise-free input (one run each); earlier time windows.

## 4. Unit of analysis and number of networks
The network is the unit. Trials within a network are averaged first.
E1's HORN scores (best, training noise, of 7) were 5, 6, 6, 5, 7, 6, 7, 5: mean loss 0.16, SD 0.12. All EI-RNNs scored 7. First findings tend to shrink, so we simulated the full decision rule
(2,000 runs, `confirm_stats.py`), keeping only part of HORN's loss:

| Networks per type | chance of "supported" if all of E1's loss recurs | two thirds | half |
|---|---|---|---|
| 8 | 0.88 | 0.56 | 0.27 |
| 12 | 0.99 | 0.85 | 0.59 |
| **16** | 1.00 | **0.89** | 0.56 |

If the EI-RNN also loses 2% of its trials, the figures for 16 are 0.97, 0.67 and 0.30. With no true difference, 16 networks gave "refuted" in over 99% of simulated runs and "supported" in none. **So 16 is adequate for
an effect at least two thirds as large as E1's, and weak below that.** HORN-v's E1 loss is about three times larger.

## 5. Primary contrasts and rules
Two contrasts: **EI-RNN minus HORN** and **EI-RNN minus HORN-v**, each a difference in mean score.
- *Test*: exact two-sided permutation test on network scores, Holm-corrected over the two. It assumes no distribution and stays valid if every EI-RNN scores 35 of 35.
- *Interval*: 97.5% each (95% for the pair), Welch type with 15 degrees of freedom. At the ceiling the sample variance is zero, which would make the interval falsely narrow. So each group's SD is
  at least the value it would have if one of its networks lost one tempo. The interval is approximate; the test is exact.
- *Smallest difference that matters*: 1/14 (0.071), meaning one lost tempo in every second network. This is our judgement.

| Verdict | Rule |
|---|---|
| **Supported** | Holm p < 0.05 **and** difference >= 0.071 |
| **Refuted** | not supported, and the whole interval lies below 0.071 |
| **Inconclusive** | anything else |

## 6. One secondary question: 5 Hz
Six of HORN's nine misses in E1 (best checkpoint) were at 5 Hz. For each new HORN: share on tempo at the other six tempi minus share at 5 Hz. Exact two-sided sign-flip test over
the 16 networks. "Yes" needs p < 0.05 and a positive mean. No correction is applied, because it is one question, labelled secondary.

## 7. What each outcome allows
| Outcome | You may say |
|---|---|
| Supported (HORN) | "In new networks trained by our recipe, the HORNs lost the requested tempo more often than the paper-type networks over 45-50 s, by X" |
| Refuted (HORN) | "The gap seen in E1's best checkpoints did not come back at a size that matters" |
| Inconclusive | "Sixteen networks could not settle it", with the interval |
| HORN-v, any | The same sentences, about HORNs with position feedback |

**Never say:** that a HORN cannot hold a tempo; that oscillators are worse at rhythm; or why the difference exists.

**Known confounds**
- The types differ in more than oscillation: rectified units and E/I signs against tanh, one state variable per unit against two, and which noise reaches the state.
- Learning rates and clipping differ, because each type was tuned separately, for error on the 2 s task and not for holding a tempo.
- Trainable values are 252,001 for EI-RNN and HORN, and 252,501 for HORN-v.
- Training scores one second of continuation. This measures how that carries over to 50 s, which no network was asked to do.
- "Best" equalises the budget, not the error reached.

## 8. Jobs
`confirm_jobs/ZC_*.json`, not yet queued: 6 training jobs, 3 evaluation jobs, 1 report. Training continues from its last check after an interruption. Expected total: about 4.5 GPU-hours
(E1's batches took 0.43, 0.73 and 0.85 hours for the three types while sharing the GPU, plus roughly 10 minutes of evaluation per type).

## 9. Check of the code on E1's networks
Same measurement, one noise repeat, at 45-50 s, of 56: EI-RNN 56 matched / 56 best and HORN 17 / 47, all equal to the earlier counts. HORN-v gave 32 / 30 where the earlier script gave 33 / 29.
One trial each way, which we put down to rounding and noise.

## Changes after this date
- 30 December 2026, before any new network was trained: the seed-overlap check now retries if another job is saving its progress file at that moment. No setting, measure or rule changed.
- 31 December 2026, 02:16 UTC: all 48 networks trained and evaluated; report in `results/confirm/confirm_summary.md`. Both primary contrasts supported (EI-RNN minus HORN +0.184, EI-RNN minus HORN-v +0.412). Training was interrupted by a server restart at about 18:16 UTC on 30 December, before any ZC job had started, so no confirmation network was affected. Nothing in this plan was changed after the results.
