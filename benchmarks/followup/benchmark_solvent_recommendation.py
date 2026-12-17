"""Would a solvent recommended from CSP5 predictions really pull two overlapping 1H signals apart?

Data: the impurity table that ships with the app (Fulmer et al., Organometallics 2010, 29, 2176,
doi 10.1021/om100106e, SI Table S1): one compound's signals measured in several solvents. Used here: the 49
compounds below, in the nine solvents the app has a CSP5 1H model for.
Two signals of different compounds stand in for two compounds of a mixture. For every pair that
overlaps in the starting solvent (measured shifts closer than --overlap ppm) the recommender picks
the solvent in which the predicted shifts are furthest apart; the measured shifts in that solvent say
whether the pair is then resolved (further apart than --resolved ppm).

Two steps, so that the analysis never predicts again:
  predict  (needs the app's prediction runtime; under a minute on a laptop CPU)
      python benchmarks/followup/benchmark_solvent_recommendation.py predict --out work/solvent_predictions.json
  analyze  (numpy only)
      python benchmarks/followup/benchmark_solvent_recommendation.py analyze --predictions work/solvent_predictions.json --out work/solvent.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

TABLE = paths.APP_SRC / "reactionnmr" / "data" / "common_impurities.json"
SMILES = {
    "1,2-dichloroethane": "ClCCCl", "1,2-dimethoxyethane": "COCCOC", "1,4-dioxane": "C1COCCO1",
    "18-crown-6": "C1COCCOCCOCCOCCOCCO1", "2-propanol": "CC(C)O", "BHT": "Cc1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1",
    "HMPA": "CN(C)P(=O)(N(C)C)N(C)C", "acetic acid": "CC(=O)O", "acetone": "CC(C)=O", "acetonitrile": "CC#N",
    "allyl acetate": "CC(=O)OCC=C", "benzaldehyde": "O=Cc1ccccc1", "benzene": "c1ccccc1", "chloroform": "ClC(Cl)Cl",
    "cyclohexane": "C1CCCCC1", "cyclohexanone": "O=C1CCCCC1", "diallyl carbonate": "C=CCOC(=O)OCC=C",
    "dichloromethane": "ClCCl", "diethyl ether": "CCOCC", "diglyme": "COCCOCCOC", "dimethyl carbonate": "COC(=O)OC",
    "dimethyl malonate": "COC(=O)CC(=O)OC", "dimethyl sulfoxide": "CS(C)=O", "dimethylacetamide": "CC(=O)N(C)C",
    "dimethylformamide": "CN(C)C=O", "ethane": "CC", "ethanol": "CCO", "ethyl acetate": "CCOC(C)=O",
    "ethyl methyl ketone": "CCC(C)=O", "ethylene": "C=C", "ethylene glycol": "OCCO", "furan": "c1ccoc1",
    "hexamethylbenzene": "Cc1c(C)c(C)c(C)c(C)c1C", "hexamethyldisiloxane": "C[Si](C)(C)O[Si](C)(C)C",
    "imidazole": "c1c[nH]cn1", "methane": "C", "methanol": "CO", "n-hexane": "CCCCCC", "n-pentane": "CCCCC",
    "nitromethane": "C[N+](=O)[O-]", "propane": "CCC", "propylene": "CC=C", "pyridine": "c1ccncc1",
    "pyrrole": "c1cc[nH]c1", "pyrrolidine": "C1CCNC1", "tert-butyl alcohol": "CC(C)(C)O",
    "tetrahydrofuran": "C1CCOC1", "toluene": "Cc1ccccc1", "triethylamine": "CCN(CC)CC",
}
# Table solvent name -> CSP5 solvent key. Chloroform has no solvent-specific model.
CSP5_SOLVENT = {"tetrahydrofuran": "thf-d8", "dichloromethane": "cd2cl2", "benzene": "c6d6", "acetone": "cd3cocd3",
                "dimethylsulfoxide": "dmso-d6", "acetonitrile": "cd3cn", "methanol": "cd3od", "water": "d2o",
                "chloroform": None}


def predict(arguments):
    sys.path.insert(0, str(arguments.package_path))
    import torch
    from csp5 import predict_smiles
    torch.set_num_threads(arguments.threads)
    names = sorted(SMILES)
    shifts = {}
    for solvent, key in CSP5_SOLVENT.items():
        model = {"solvent": key} if key else {"model_name": "CSP5q-1H"}   # what the app uses for each solvent
        result = predict_smiles([SMILES[name] for name in names], nucleus="1H", random_seed=2026, **model)
        per_compound = {}
        for record in result.molecule_records:
            rows = result.predictions[result.predictions["molecule_id"] == record.molecule_id]
            per_compound[names[int(record.molecule_id)]] = {
                int(row.atom_index): float(row.shift_ppm) for row in rows.itertuples()
                if record.mol.GetAtomWithIdx(int(row.atom_index)).GetNeighbors()[0].GetAtomicNum() not in (7, 8, 16)}
        shifts[solvent] = {"model": result.model_name, "compounds": per_compound}
        print(solvent, result.model_name, flush=True)
    report = {"environment": {"python": platform.python_version(), "torch": torch.__version__, "csp5": version("csp5"),
                              "threads": arguments.threads, "platform": platform.system(), "device": "cpu"},
              "shifts": shifts}
    arguments.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def _atom_groups(predicted, observed):
    """Give every predicted hydrogen to one measured signal, keeping shift order, at least one each.

    Returns the atom indices of each measured signal, in the order of ``observed``.
    """
    atoms = sorted(predicted, key=predicted.get)
    p, order = np.array([predicted[a] for a in atoms]), np.argsort(observed)
    e = np.asarray(observed, dtype=float)[order]
    n, m = len(p), len(e)
    cost = np.full((n, m), np.inf)
    cost[0, 0] = abs(p[0] - e[0])
    for i in range(1, n):
        for j in range(min(i + 1, m)):
            cost[i, j] = abs(p[i] - e[j]) + min(cost[i - 1, j], cost[i - 1, j - 1] if j else np.inf)
    groups, j = [[] for _ in e], m - 1
    for i in range(n - 1, -1, -1):
        groups[j].append(atoms[i])
        if i and j and cost[i - 1, j - 1] <= cost[i - 1, j]:
            j -= 1
    result = [None] * m
    for position, group in zip(order, groups):
        result[int(position)] = group
    return result


def signals(table, shifts, reference="chloroform"):
    """One row per measured signal: its measured and predicted shift in every solvent that has both.

    Atoms are given to signals once, in the reference solvent, and the same atoms are followed into
    every other solvent, as the app would follow one compound's signal.
    """
    rows = []
    for compound in table["compounds"]:
        name = compound["name"]
        measured = [s for s in compound["signals"] if not any(tag in s["environment"] for tag in ("OH", "NH"))
                    and s["regions_ppm"].get(reference)]
        predicted = shifts[reference]["compounds"].get(name)
        if name not in SMILES or not measured or not predicted or len(predicted) < len(measured):
            continue
        groups = _atom_groups({int(a): v for a, v in predicted.items()},
                              [float(np.mean(s["regions_ppm"][reference])) for s in measured])
        for signal, atoms in zip(measured, groups):
            row = {"compound": name, "environment": signal["environment"], "measured": {}, "predicted": {}}
            for solvent in shifts:
                region = signal["regions_ppm"].get(solvent)
                values = shifts[solvent]["compounds"].get(name, {})
                if region and all(str(a) in values or a in values for a in atoms):
                    row["measured"][solvent] = float(np.mean(region))
                    row["predicted"][solvent] = float(np.mean([values.get(str(a), values.get(a)) for a in atoms]))
            rows.append(row)
    return rows


def induced_shifts(rows, start):
    """Measured and predicted change of each signal's shift on going from ``start`` to every other solvent."""
    measured, predicted = [], []
    for row in rows:
        if start not in row["measured"]:
            continue
        for solvent in row["measured"]:
            if solvent != start:
                measured.append(row["measured"][solvent] - row["measured"][start])
                predicted.append(row["predicted"][solvent] - row["predicted"][start])
    return np.array(measured), np.array(predicted)


def overlapping(rows, start, overlap):
    """Pairs of signals of different compounds measured closer than ``overlap`` ppm in ``start``."""
    return [(a, b) for a, b in combinations(rows, 2)
            if a["compound"] != b["compound"] and start in a["measured"] and start in b["measured"]
            and abs(a["measured"][start] - b["measured"][start]) < overlap]


def recommend(rows, start, overlap, resolved):
    """One solvent per overlapping pair: the largest predicted separation, against always benzene and a random solvent."""
    pairs = []
    for a, b in overlapping(rows, start, overlap):
        others = [s for s in a["measured"] if s != start and s in b["measured"]]
        if len(others) >= 2:
            measured = {s: abs(a["measured"][s] - b["measured"][s]) >= resolved for s in others}
            pairs.append((measured, max(others, key=lambda s: abs(a["predicted"][s] - b["predicted"][s]))))
    return {"pairs": len(pairs), "top_choice_resolved": sum(measured[choice] for measured, choice in pairs),
            "benzene_resolved": sum(measured.get("benzene", False) for measured, _ in pairs),
            "random_solvent_resolves": float(np.mean([np.mean(list(measured.values())) for measured, _ in pairs]))}


def listing(rows, start, overlap, resolved, margins):
    """Every solvent listed for a pair (predicted separation at least the margin), as the app lists them."""
    entries = [(abs(a["predicted"][s] - b["predicted"][s]), abs(a["measured"][s] - b["measured"][s]))
               for a, b in overlapping(rows, start, overlap) for s in a["measured"] if s != start and s in b["measured"]]
    return {"switches": len(entries),
            "by_predicted_separation": [{"at_least_ppm": margin, "listed": sum(p >= margin for p, _ in entries),
                                         "resolved": sum(m >= resolved for p, m in entries if p >= margin)} for margin in margins]}


def analyze(arguments):
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    report = json.loads(arguments.predictions.read_text(encoding="utf-8"))
    rows = signals(table, report["shifts"])
    result = {"environment": report["environment"], "models": {solvent: value["model"] for solvent, value in report["shifts"].items()},
              "signals": len(rows), "compounds": len({row["compound"] for row in rows}),
              "overlap_ppm": arguments.overlap, "resolved_ppm": arguments.resolved, "starts": {}}
    for start in arguments.start:
        measured, predicted = induced_shifts(rows, start)
        moved = np.abs(measured) >= arguments.resolved
        result["starts"][start] = {
            "shift_change": {"error_mean_abs_ppm": float(np.mean(np.abs(predicted - measured))),
                             "pearson_r": float(np.corrcoef(measured, predicted)[0, 1]),
                             "same_sign_among_moved": float(np.mean(np.sign(measured[moved]) == np.sign(predicted[moved])))},
            "one_solvent": recommend(rows, start, arguments.overlap, arguments.resolved),
            "listed": listing(rows, start, arguments.overlap, arguments.resolved, arguments.margins)}
    starts = result["starts"].values()
    result["all_starts"] = {
        "pairs": sum(entry["one_solvent"]["pairs"] for entry in starts),
        "switches": sum(entry["listed"]["switches"] for entry in starts),
        "by_predicted_separation": [{"at_least_ppm": margin,
                                     "listed": sum(entry["listed"]["by_predicted_separation"][i]["listed"] for entry in starts),
                                     "resolved": sum(entry["listed"]["by_predicted_separation"][i]["resolved"] for entry in starts)}
                                    for i, margin in enumerate(arguments.margins)]}
    arguments.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("predict")
    step.add_argument("--package-path", type=Path, default=paths.PREDICTION, help="folder holding the csp5 package (default: the app's prediction runtime)")
    step.add_argument("--out", type=Path, required=True)
    step.add_argument("--threads", type=int, default=4)
    step.set_defaults(run=predict)
    step = steps.add_parser("analyze")
    step.add_argument("--predictions", type=Path, required=True)
    step.add_argument("--out", type=Path, required=True)
    step.add_argument("--start", nargs="+", default=["chloroform", "dimethylsulfoxide", "acetonitrile", "methanol"])
    step.add_argument("--overlap", type=float, default=0.03)
    step.add_argument("--resolved", type=float, default=0.05)
    step.add_argument("--margins", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2])
    step.set_defaults(run=analyze)
    arguments = parser.parse_args()
    arguments.run(arguments)


if __name__ == "__main__":
    main()
