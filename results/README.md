# Results

One result set per benchmark. Nothing here is edited by hand, and the mixtures' scorer refuses to write into this
folder. Every cell is one run of a model that does not answer the same way twice.

## mixtures

The 25 simulated mixtures, six arms. `oprd25_scores.json` (one row per mixture and arm, 150 rows) and
`oprd25_score.txt` (the printed table) are the scorer's output:

    python benchmarks/virtual_crudes/score_oprd25.py --records results/mixtures/records --rows results/mixtures/oprd25_scores.json --out work/scores

Four of the six arms have a record for every mixture in `records/<mixture>/` (100 files), and the scorer computes
their rows from those records. The rows of the two Opus 5.5 arms are those of their run on 2026-12-09, which the
scorer carries over from the score file (`--rows`).

| Arm | Record in `records/<mixture>/` | Run | Model, effort |
|---|---|---|---|
| No-model fit | `no-model.json` | 2026-12-15, app 0.4.25 | none |
| Opus chat, pictures | scores of 2026-12-09 | 2026-12-09 | Opus 5.5, medium |
| Quick analysis | scores of 2026-12-09 | 2026-12-09, app commit f3e4cce2 | the app's default (Opus 5.5, medium) |
| Fable chat, code, one sentence | `chat_fable.json` | 2026-12-15 | Fable 5.2, high |
| Fable chat, code, the app's report fields | `chat_fable_fields.json` | 2026-12-16 | Fable 5.2, high |
| Full Analysis | `full_analysis.json` | 2026-12-16, app 0.4.27 | the app's default (Fable 5.2: medium, then high on what the first report left open) |

Windows 11 laptop (Core Ultra 9 185H, 32 GB), Python 3.13.1, anthropic SDK 2.12.0, CSP5 0.2.19.

What a record holds:

- `no-model.json`: the compounds the app lists, each with its structure, the word the app shows for it (Found,
  Possibly, Not found or Not checked) and its amount; the app's notes on the analysis; and its time
  (`analysis_seconds`).
- `chat_fable.json` and `chat_fable_fields.json`: the model's final reply in full (`reply`) and the answer read from
  it (`report`); for each request of the run its stop reason, time and token counts (`calls`); the number of times
  the model ran code (`code_steps`); and the run's token counts by kind, dollars and seconds.
- `full_analysis.json`: the report the app saved (`report`: the compounds with confidence, amount, evidence and signals,
  the sets of compounds it could not tell apart, the unknowns and the signal ledger), the app's summary of the run,
  and its passes, turns, token counts, dollars and seconds. `seconds` is the time of the Full Analysis itself; it
  starts from a copy of the mixture's no-model experiment, whose time is `analysis_seconds` in `no-model.json`.

Notes on the runs:

- **The two Opus 5.5 arms** were run once, on 2026-12-09. Their scores are kept: 50 rows in `oprd25_scores.json`,
  and `opus_arms_2026-12-09_score.txt`, the scorer's printed table of that day for these two arms, with their side
  products split by tier. Its tier headings count the side products by the tiers of that day (6, 23, 12, 22). With
  the tiers of app release 1.0.0 (6, 25, 13, 19; `assign_tiers.py`) the two arms' counts in each tier are the same:
  the three side products that changed tier are in mixture O04, where neither arm named a side product. On
  2026-12-15 Opus 5.5 declined the pictures request (stop reason `refusal`, no output) for the first three mixtures
  and the arms were stopped: `opus_refusals/` holds those three records.
- **Full Analysis** made a second pass on 14 of the 25 mixtures (`passes` in the record). `dollars`, `seconds` and
  `turns` cover both passes. For those 14 the harness of that day kept only the second pass's token counts
  (`tokens_detail_second_pass`, `dollars_second_pass`); `app_arms.py` now records both.
- **The baseline with the app's fields**: the connection dropped once (O04, after 751 s) and the request was sent
  again. The dropped attempt was billed and is not in that record's `dollars` (`dollars_exact` is false).
- `oprd25_qc_report.json`: the report of `verify_oprd25_tubes.py` on the mixtures as built for the runs of 2026-12-15
  and 2026-12-16. Its checks of the files, of the keys against the compositions and of the app reading each bundle
  found no problem (`problems` is empty). Beside them it records what it measured in the spectra: each spectrum's
  signal-to-noise ratio next to its target, the largest error of a 1H region's area, and, for the 22 side products
  that have a 1H signal of their own, that signal's integral over the key's amount. The no-model fit scores the same
  on this build and on that of 2026-12-09 in every count but one (O19: five structures named that are not in the
  mixture, six on 2026-12-09).
- `no_model_times_quiet.json`: no-model fit times on an idle laptop, three mixtures at a time (median 1.4 min). The
  seconds in the no-model rows of the score files were taken while the model arms ran.

The spectra of the mixtures are `simulated_mixtures_spectra.zip` in the paper's data deposit; `data/fetch.py deposit`
unpacks them to `data/bundles/oprd25/`.

## run_2026-12-15

- `oprd_imp/replies/{scheme_only,app_prompt}/`: one file per reaction (136 each) with the question sent, the reply
  and the tokens billed. The `app_prompt` question is that of `benchmarks/oprd_candidates/app_prompt.txt`, the
  benchmark's prompt file. `scores.json`: the scorer's output on app 1.0.0
  (`python benchmarks/oprd_candidates/score.py`, after `data/fetch.py oprd` and `build_pools.py`).
- `followup/`: `next_experiment.json`, the terpene test on app 1.0.0 (its peak lists and predictions rebuilt from the
  Zenodo files with that version); `solvent_predictions.json` and `solvent_result.json`, the solvent test (CSP5 0.2.19).
