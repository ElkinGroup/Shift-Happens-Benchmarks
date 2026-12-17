# Laboratory reactions (Figures 3–5)

The data of the four laboratory reactions and the 16-vial screen are in the paper's data deposit
([doi:10.5281/zenodo.25333041](https://doi.org/10.5281/zenodo.25333041)), whose own README
describes the files. A sample has an input (the reaction bundle: spectra, LC–MS where recorded, and the scheme; for
the tetrapeptide an experiment file) and an output (the analyzed experiment exported from Shift Happens).

| Sample | Manuscript | Input | Output |
|---|---|---|---|
| Mitsunobu amidation in THF | Figure 3A, Table S4 | `mitsunobu.zip` | `mitsunobu.shexp` |
| Neat THF used in the Mitsunobu amidation (1H; the check for n-propanol) | | `mitsunobu_thf_check.zip` | |
| 4-Ethoxyacetanilide + NOBF4, analyzed at 30 min | Figure 3B, Table S4 | `nitrosation.zip` | `nitrosation.shexp` |
| 4-Ethoxyacetanilide + NOBF4, the same spectra analyzed at 71 h | Figure 3B | `nitrosation_71h.zip` | `nitrosation_71h.shexp` |
| TpW(NO)(PMe3)(cyclohexene) photolysis in C6D6 | Figure 4A, Table S4 | `tungsten_photolysis.zip` | `tungsten_photolysis.shexp` |
| Nitroxyl tetrapeptide oxoammonium salt | Figure 4B, Table S4 | `tetrapeptide_input.shexp` | `tetrapeptide.shexp` |
| Photoredox screen, vials A–P (64 NMR spectra, 16 UPLC–DAD–MS runs) | Figure 5A–C, Table S5 | `screen_vial_A.zip` … `screen_vial_P.zip` | `screen_vial_A.shexp` … `screen_vial_P.shexp` |

To open an input or an output, start Shift Happens and drop the file on the start screen. A bundle (`.zip`) opens as
a new experiment with its spectra, timepoints and scheme; an output opens with the analysis as it stood.

The deposit also holds the 25 simulated mixtures: `simulated_mixtures_spectra.zip` (their spectra and schemes) and
`simulated_mixtures_results.zip` (the compositions, answer keys, run records and scores that are in this repository
under `benchmarks/virtual_crudes/` and `results/mixtures/`).
