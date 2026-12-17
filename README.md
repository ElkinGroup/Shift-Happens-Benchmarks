# Shift Happens Benchmarks

Benchmark scripts, the compositions and answer keys of the simulated mixtures, run records, scores and the figure
script for *"An App for Automatic Structure Elucidation of Crude Reaction Mixtures"*.
The app is at [ElkinGroup/Shift-Happens](https://github.com/ElkinGroup/Shift-Happens). The spectra of the simulated
mixtures and the laboratory data are in the paper's data deposit, [doi:10.5281/zenodo.25333041](https://doi.org/10.5281/zenodo.25333041)
(`data/fetch.py`, `experiments/README.md`). This repository is archived at [doi:10.5281/zenodo.25333412](https://doi.org/10.5281/zenodo.25333412).

| Benchmark | In the paper | What is measured | Folder |
|---|---|---|---|
| OPRD-Imp candidate coverage | Figure 2B, Table S1 | How many of the 341 impurities that formed (in 136 of the 229 reactions; 61 of the 62 papers) each way of proposing candidates contains | `benchmarks/oprd_candidates/` |
| Simulated mixtures O01–O25 | Figure 2C–D, Table S3 | Which of 114 species (63 side products not in the scheme) each arm names with confidence and quantifies within a factor of two; structures are matched by constitution | `benchmarks/virtual_crudes/` |
| Follow-up tests | Table S2 | Verdicts on terpene mixtures with and without HSQC; separation of overlapped signals across nine solvents | `benchmarks/followup/` |
| Laboratory experiments | Figures 3–5 | Five studies on measured spectra | `experiments/` |

## What can be checked without paying

Scoring needs no model and no key. From a clone, with the app installed:

```bash
pip install -e ../Shift-Happens        # the scripts import the app; or set SHIFT_HAPPENS_SRC to its src folder
pip install -r requirements.txt

# Simulated mixtures: re-score the four arms that have records (the rows of the two Opus 5.5 arms are carried over from --rows)
python benchmarks/virtual_crudes/score_oprd25.py --records results/mixtures/records \
    --rows results/mixtures/oprd25_scores.json --out work/scores

# Terpene follow-up test (Table S2A; seconds), from the peak lists and predictions in terpene_mixtures.json
python benchmarks/followup/benchmark_next_experiment.py

# Solvent follow-up test (Table S2B), from the saved CSP5 predictions
python benchmarks/followup/benchmark_solvent_recommendation.py analyze \
    --predictions results/run_2026-12-15/followup/solvent_predictions.json --out work/solvent.json

# Figure 2 panels from score files
python figures/build_figure_2_plots.py
```

Every script that predicts shifts (rebuilding the follow-up tests or the mixtures, and each run of the app) needs
two more things. One is the app's `predict` extra: PyTorch, pandas, scikit-learn and tqdm, which the prediction
workers import. The other is the app's prediction runtime: CSP5, and NMRNet for the mixtures (an installed kit of the
app has it; from a source checkout run the app's `scripts/setup_csp5.py` and `scripts/setup_nmrnet.py`, or set
`SHIFT_HAPPENS_PREDICTION` to its folder). With both, the two follow-up tests can be rebuilt from their sources in
about a minute:

```bash
pip install -e "../Shift-Happens[predict]"
python data/fetch.py terpenes                                        # doi 10.5281/zenodo.4897295, CC BY 4.0, 91 MB
python benchmarks/followup/build_terpene_mixtures.py                 # picks the HSQC maps, predicts the 12 candidates
python benchmarks/followup/benchmark_solvent_recommendation.py predict --out work/solvent_predictions.json
```

The solvent test needs no download: its table of measured shifts (Fulmer et al., doi 10.1021/om100106e) ships with
the app. Predicted shifts can differ in the last digits between RDKit builds, so a rebuilt file may not be identical
on another platform.

The candidate benchmark also re-scores without a model. It reads OPRD-Imp from where its authors published it and
the app's candidates for the 229 reactions, which take about 4 minutes to build on a laptop (8 processes):

```bash
python data/fetch.py oprd                                            # doi 10.6084/m9.figshare.34075524 v1, CC BY 4.0, 0.6 MB
python benchmarks/oprd_candidates/build_pools.py                     # the app's templates and candidate pool
python benchmarks/oprd_candidates/score.py                           # Table S1 from the replies in results/
```

`results/README.md` says what each folder holds and which records exist.

## How the 25 simulated mixtures were made

`benchmarks/virtual_crudes/oprd25_virtual_crudes.json` holds the 25 compositions and the seed, and is the fixed
input of everything else: `build_oprd25_tubes.py` turns it into spectra and answer keys. The answer keys and the
scheme each arm is given are in `benchmarks/virtual_crudes/keys/`; the spectra are `simulated_mixtures_spectra.zip` in
the paper's data deposit (`python data/fetch.py deposit` unpacks it to `data/bundles/oprd25/`). The compositions were
drawn once, on 2026-12-09, by the rules below, and the file is the record of that draw:

- **Reactions.** An OPRD-Imp record qualifies if its product is one neutral organic molecule of 12 to 48 heavy atoms;
  it has one or two neutral organic reactants; none of these holds boron, fluorine, an acyl or sulfonyl chloride, an
  N-halosuccinimide, or Li, Na, K, Mg, Al or Zn; and at least one of its impurities is labeled `minor_product`, is one
  neutral molecule of 6 to 52 heavy atoms, differs from the reactants and the product, is absent from the app's own
  data (`shifts.in_app_data`: its stored measured shifts and its index of patent molecules) and has every C-H and
  carbon predicted by NMRNet. The first four such impurities of a record are its side products.
- **One reaction per paper**, preferring 2 to 4 side products, then more side products, then a product nearest 26
  heavy atoms. **25 papers**, ranked by: 2 to 4 side products; product of 15 to 42 heavy atoms; a named reaction
  class; product nearest 26 heavy atoms; paper number.
- **Amounts** (seed 20261209), in mol per mol of the limiting reactant charged (`raw_amount`). Product 0.50 to 0.78.
  Each side product at a ratio to the product of 0.032 to 0.41 (`ratio_to_product`), drawn from side-product-to-product
  ratios measured in our own crude spectra; the side products of one mixture sum to 0.02 to 0.42. Limiting reactant
  left 0.08 to 0.33 (0.08 in 19 of the 25 mixtures), so that product, side products and reactant left sum to 1. One
  mixture (O16) also keeps 0.68 of a second reactant. Amounts are stored as mole shares that sum to 1 (`share`).
Every species' shifts come from NMRNet (the app itself predicts with CSP5).

Each side product also carries a tier (`app_tier`): where the candidate rules of app release 1.0.0 place it when given
the mixture's scheme. Of the 63 side products, 6 are on the ticked checklist, 25 on the wider checklist, 13 in the
1,000-structure pool and 19 outside the pool. `assign_tiers.py` computes the tiers (about two minutes, no model); they
are used only to split the score table.

## Running the model arms again (billed)

These call the Anthropic API with the key stored in the app (enter it in the app first; `ANTHROPIC_API_KEY` is not
read). One pass costs about US$510: mixtures about US$490 (per mixture: the one-sentence baseline and Full Analysis
about US$5 each, the baseline asked for the app's report fields about US$9, the two Opus arms about US$0.60 together),
candidate benchmark about US$17. Answers differ from run to run. Opus 5.5 declined the pictures request on
2026-12-15 (`results/mixtures/opus_refusals/`), so the two Opus arms may not run.

The app's arms run the app as it is installed: Quick analysis and Full Analysis use the app's default model and
effort. From release 0.4.27, Full Analysis runs at medium effort and then, where its first report leaves an unknown
with candidate structures or a set of compounds it could not tell apart, makes a second pass at high effort on those.
The no-model fit of each mixture runs with empty settings and library folders of its own (`prep_oprd_batch.py`);
Quick analysis and Full Analysis start from a copy of that experiment and run with the settings and the library of
measured compounds of the installed app. The two baselines are Fable 5.2 with code execution at high effort; their
requests are `ASK` in `run_arm.py` and `prompt_fields.txt`.

The candidate benchmark's two questions are `SCHEME_ONLY` in `ask_model.py` and `app_prompt.txt`. `app_prompt.txt` is
this benchmark's prompt file and the text it sent: it asks for at most 15 structures. It opens as the app's own
request for further candidates does (`consult.FIRST_LOOK` in release 1.0.0); the app's request then gives longer
instructions and allows 25 structures.

```bash
python data/fetch.py deposit                                      # spectra of the 25 mixtures (94 MB)
python benchmarks/virtual_crudes/prep_oprd_batch.py               # no-model fit and pictures (free, about 4 h)
python benchmarks/virtual_crudes/run_oprd_arms.py opus            # billed
python benchmarks/virtual_crudes/run_oprd_arms.py fable           # billed
python benchmarks/virtual_crudes/score_oprd25.py

python benchmarks/oprd_candidates/ask_model.py scheme_only        # billed
python benchmarks/oprd_candidates/ask_model.py app_prompt         # billed
python benchmarks/oprd_candidates/score.py --replies work/oprd/replies
```

Runs are written to `work/` (never committed). The mixtures can also be rebuilt from their compositions with
`build_oprd25_tubes.py` (after `data/fetch.py oprd`; about 4 minutes); this needs the `predict` extra and the
prediction runtime. A rebuild gives the same keys; a few points of some 1H files can differ by one count in ten
million. `verify_oprd25_tubes.py` then checks the files, the keys against the compositions and that the app reads each
bundle, and records what it measures in the spectra: each spectrum's signal-to-noise ratio beside its target, the
largest error of a 1H region's area and, for a side product with a 1H signal of its own, that signal's integral over
the key's amount.

## Layout

```text
benchmarks/
  paths.py             every location the scripts use
  oprd_candidates/     candidate benchmark: build_pools, ask_model (with app_prompt.txt, the benchmark's prompt file),
                       score; structures is shared
  virtual_crudes/      compositions (oprd25_virtual_crudes.json), answer keys and schemes (keys/), simulator
                       (build_oprd25_tubes, make_tube, sim, rawfiles, shifts, verify_oprd25_tubes with measure_real),
                       tiers (assign_tiers), runners (prep_oprd_batch with run_no_model and make_plain_inputs,
                       run_oprd_arms, run_arm with prompt_fields.txt, app_arms) and scorer (score_oprd25, scoring)
  followup/            terpene and solvent tests
data/fetch.py          downloads the terpene dataset, OPRD-Imp or the mixtures' spectra from the data deposit, each checked
                       against its SHA-256 (the deposit's are in data/SHA256SUMS.txt)
experiments/README.md  the laboratory studies and how to open them in the app
figures/               Figure 2 panels from score files
results/               mixtures/ (the simulated mixtures) and run_2026-12-15/ (candidate benchmark, follow-up tests)
```

## License

MIT ([`LICENSE`](LICENSE)). OPRD-Imp, the terpene mixtures and the solvent shift tables keep the terms of their
sources.
