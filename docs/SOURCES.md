# Sources for every number on the page

Paths are relative to the repository root. Each value was read from the file named, not from the prose documents.

| Page element | File and key |
|---|---|
| Hero scene and Try it demo | Not data. Equations and parameters from `beatrnn/reduced.py` (`Params`, `ReducedModel.rhs`); checked against `results/reduced.json` `three_var.periods.*.adaptive` |
| Headline 15 of 25; strips and scorecard counts | `results/verdict_reduced.json`, `results/verdict_train_adam_matched.json` (count of `status`) |
| Stats 12 / 12, 0.7%, 0 / 5; SGD error 0.331; 12 not testable | `results/verdict_train_adam_matched.json` R1 note; `results/verdict_train_sgd_matched.json` |
| Chart: frequency against cue | `results/reduced.npz` `three_var_cycles`, `two_var_cycles` (column 0 cue, column 1 period in ms; plotted as 1000 / period) |
| Table: reduced-model checks | `results/verdict_reduced.json`; `results/reduced.json` (`tau_z_hopf_ms`, `sync`, `freq_range_hz`) |
| Rounding range 0.11 to 0.30, 200 draws | `results/reduced.json` `rounding.m3_fold`; `configs/reduced.json` `n_rounding` |
| Table: trained-network checks | `results/verdict_train_adam_matched.json` |
| Chart: group sizes | Paper values from `TARGETS.md` R4; `results/rnn/train_adam_matched/seed*.json` `group_share` (median); `checks/regrouped.json` `n` (median share) |
| Regrouped silencing (98% without Int-E, none without Tap-E, Tap-I, Int-I) | `checks/regrouped.json` `silencing.*.frac_osc` |
| Table: onset route 9 of 12, 0 of 12, 6 of 8, 8 of 8 | `checks/lead_onset/part0` and `part6` `results/posthoc/onset_clean_EI-RNN.json`, `onset_mean_EI-RNN.json` (`law`); `extensions/B_robustness/results/summary.json` `matched.arms.EI-RNN.verdicts`; `extensions/B_robustness/results/posthoc/onset_mean_EI-RNN.json` |
| A1 verdict counts (8 / 4; 2 / 10) | `extensions/A_mechanism/results/summary.json`, `results_regrouped/summary.json` `E1a.counts` |
| A1 chart, 0 to 0.67, 12 of 12 | `extensions/A_mechanism/results_noise_check/summary.json` (`E1a corrected clean/mean`, `E1a planned clean/mean`) |
| Planned Int-I share 63 to 81% | `results/rnn/train_adam_matched/seed*.json` `group_share.IntI` |
| Exploratory order chart | `extensions/A_mechanism/results_noise_check/summary.json` (`order E clean`, `order output clean`, `wins8`, `phase8 lost by cue`, `phase8 ratio by cue`) |
| A2 forest and counts | `extensions/A_mechanism/results/summary.json` and `results_regrouped/summary.json` (`E2_published`, `E2_own`, `E2_ceiling_other_networks`); baselines, Tap-E score and gain ratio: median over `results/e2/seed*.json` and `results_regrouped/e2/seed*.json` `published.median` and `published.cases` |
| B1 forest, time-window chart, 100 / 82 / 59%, 15 of 16, 4 of 16 | `extensions/B_robustness/results/confirm/confirm_summary.json` (`scores`, `contrasts`, `windows`, `by_cue`); windows defined in `extensions/B_robustness/confirm_tempo.py` `WIN`; threshold 0.071 in `CONFIRM_TEMPO.md` |
| B2 bar chart, hypothesis table, 0.798, 2 of 8, 0 of 8 | `extensions/B_robustness/results/summary.json` (`matched` and `best`: `hypotheses`, `arms.*.verdicts`, `err_trained`, `bank_slope`, `sustained_all_cues`, `not_analysed`) |
| HORN "onsets" active on both sides | `extensions/B_robustness/results/posthoc/edges_edge_HORN.json` (`swing`) |
| Architecture diagram: 500 units, 400 / 100, 10 ms, 1 ms step, 10 ms pulses, 1,000 + 1,000 ms, cue = 100 / period | `beatrnn/model.py` `ModelConfig`; `beatrnn/task.py` `TaskConfig`, `cue_for_period`; group rule in `beatrnn/analysis.py` `groups` |
| Architecture diagram: edge signs | Dale's law in `beatrnn/model.py` `effective`; group-averaged weight signs identical in 12 of 12 (`results/rnn/train_adam_matched/seed*.json` `group_weights`, `checks/regrouped.json` `weights`) |
| Architecture diagram: group shares, silencing, cue range, 0.7%, 0.190, 1.581 | same files as the group-size chart and scorecard rows R2, R3, R4, R7, M1, M2 |
