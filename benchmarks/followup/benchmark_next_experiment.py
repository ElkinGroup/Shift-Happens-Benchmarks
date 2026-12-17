"""On the terpene mixtures: does the found / not-found rule give the right verdicts, and does the recommender's promise hold?

Data: terpene_mixtures.json (built by build_terpene_mixtures.py from doi 10.5281/zenodo.4897295, CC BY 4.0): five
mixtures of known composition with a measured HSQC map each; four terpenes are present and eight further ones are
listed as candidates.

Scored: every candidate's verdict against the mixing table; and, treating the HSQC as not yet acquired, whether
the candidates the recommender says would gain a signal of their own (next_experiment.own_signals, from
predictions alone) are then settled correctly.

    python benchmarks/followup/benchmark_next_experiment.py [--out result.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

paths.use_app()
from reactionnmr import next_experiment  # noqa: E402
from reactionnmr.multispectral import PATTERN_UNITS, pattern_match  # noqa: E402
from reactionnmr.screening_workflow import DISTINCT_METHOD, _judge  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "terpene_mixtures.json"


def score(fixture):
    candidates = {c["id"]: c for c in fixture["candidates"]}
    predicted = {identifier: [{"position": list(signal), "what": ""} for signal in c["hsqc_signals"]] for identifier, c in candidates.items()}
    promised = {identifier: bool(signals) for identifier, signals in next_experiment.own_signals(predicted, "HSQC").items()}
    units = (PATTERN_UNITS["1H"], PATTERN_UNITS["13C"])
    verdicts, promise, wrong_calls = {}, {"settled_correctly": 0, "settled_wrongly": 0, "left_open": 0}, []
    for case in fixture["cases"]:
        peaks = case["hsqc"]
        rows = []
        for identifier, candidate in candidates.items():
            match = pattern_match(candidate["hsqc_signals"], peaks, units)
            match.update(kind="HSQC", experiment_id="hsqc")
            rows.append({"candidate_id": identifier, "patterns": {"hsqc": match}})
        _judge(rows, {"hsqc": {"kind": "HSQC", "units": units, "peaks": peaks}}, {})
        for row in rows:
            identifier, status = row["candidate_id"], row["distinct"]["status"]
            present = case["fractions"].get(identifier, 0) > 0
            label = f"{'present' if present else 'absent'} | {status}"
            verdicts[label] = verdicts.get(label, 0) + 1
            right = (present and status == "found") or (not present and status == "not_found")
            wrong = (present and status == "not_found") or (not present and status == "found")
            if wrong:
                wrong_calls.append(f"{case['name']}: {identifier} ({label})")
            if promised[identifier]:
                promise["settled_correctly" if right else "settled_wrongly" if wrong else "left_open"] += 1
    return {"peaks_per_map": [len(case["hsqc"]) for case in fixture["cases"]], "verdicts": dict(sorted(verdicts.items())),
            "wrong_calls": wrong_calls, "candidates_promised_an_own_signal": sorted(i for i, own in promised.items() if own),
            "promised": promise}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path)
    arguments = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    result = {"environment": paths.environment(), "rule": DISTINCT_METHOD, "recommender": next_experiment.METHOD,
              "picker": fixture["picker"], "candidates": len(fixture["candidates"]), "mixtures": len(fixture["cases"]),
              **score(fixture)}
    print(json.dumps(result, indent=1))
    if arguments.out:
        arguments.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
