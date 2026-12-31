# How the paper-type networks start a beat: one test, two sets, two conditions (post hoc, exploratory)

Test: `extensions/B_robustness/posthoc/onset_mean_input.py`, unchanged; `run.py` here applies it to the reproduction's networks.
All networks are at their first RMSE of 0.13. "Paper's route" = a silent state below the onset, and a period that diverges as the cue
nears it (inverse square root; logarithmic is accepted for rectified units if the resting state also vanishes there).

| Set | No added input (the paper's stated convention) | Mean training input added (0.018 on the pulse channel) |
|---|---|---|
| Extension B, 8 networks | 6 of 8 (planned analysis) | 8 of 8 |
| Reproduction, 12 networks | 9 of 12 (seeds 1-5, 8-11) | **0 of 12** (11 finite, seed 0 undetermined) |

Not counted, no added input: seeds 6 and 7 undetermined; seed 0's reported onset is a sweep grid value with a beat on both sides, so not an onset.

- With the input added, the reproduction networks' period at onset is 397-672 ms and does not diverge. That includes seed 0: its fit is
  "undetermined", but the period is flat at 672 ms down to 0.00001 above onset.
- The steady state just below these onsets is **not the quiet rest state**. It rings at about 1-2.5 Hz, so it is the second,
  steady-*output* state. (With no added input the state below rings at 0 Hz: that is the quiet one.) `silent_below` in the data only means "swing under 0.02".
- Seeds 5, 7, 10, 11: a large beat (swing 0.54-0.83) appears abruptly while the steady-output state is still stable (to 0.01 above; seed 10 to
  0.003). The quiet state has already vanished 0.02-0.05 lower.
- Seeds 0, 2, 3: a small beat appears (swing 0.03-0.10) and grows; the steady-output state stays stable for up to 0.001 more.
- Seeds 1, 6, 9: a small oscillation grows smoothly from about 0.003 below. The reported onset is only where it crosses the 0.02 threshold.
- Seeds 4, 8: a weak beat (swing 0.13 and 0.03) already exists just below; the reported onset is a jump to a larger one.
- The quiet state still ends at a saddle-node in 12 of 12 in both conditions (`../quiet_node.py`). With the input added, the beat is not born there.

**Say:** "Without noise, as the paper analyses it, most of my networks start slow beats by the paper's route. A constant input as small as 0.018,
the average the noise leaves in training, removes it in one trained set and not in the other. So the route can be learned but is fragile."
**Do not say:** that the paper is wrong; that the task forces this route; or which training setting causes the difference (learning rate, clipping,
regulariser and seeds all differ between the sets, untested).
**Not affected:** tempo-keeping under training noise, and HORN-v's 0 of 8.
