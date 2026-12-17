"""Score the candidate benchmark (Figure 2B, Table S1): of the 341 impurities that formed in 136 of the 229 OPRD-Imp
reactions, how many does each way of proposing candidates contain? No model is asked.

    python benchmarks/oprd_candidates/score.py [--replies DIR] [--out scores.json]

Reads the dataset (data/fetch.py oprd), the pools (build_pools.py) and the model's replies (default: those of the
run in results/). An impurity is found exactly when a list holds the same compound or its mirror image
(structures.key), and by connectivity when it holds the compound with any stereochemistry. The drawn species count as
part of every list and take no place in it.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rdkit import RDLogger

import structures
from structures import paths

PRICE_IN, PRICE_OUT = 8.0, 40.0   # US$ per million tokens, Claude Fable 5.2


def replies(folder: Path) -> tuple[dict, float]:
    """Each reaction's proposed structures as [key, connectivity], and what the replies cost."""
    lists, dollars = {}, 0.0
    for path in sorted(folder.glob("*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        listed = entry["question"].partition("LISTED COMPOUNDS\n")[2].split("\n")
        found = structures.proposed(entry["reply"], [line.split()[1] for line in listed if line])
        lists[path.stem] = [structures.pair(smiles) for smiles in found]
        dollars += (entry["input_tokens"] * PRICE_IN + entry["output_tokens"] * PRICE_OUT) / 1e6
    return lists, dollars


def row(arm: str, data: dict, lists: dict, dollars: float | None = None) -> dict:
    exact = connectivity = 0
    sizes = []
    for identifier, record in data.items():
        given, mine = structures.drawn(record), lists.get(identifier)
        have = given + (mine or [])
        names, flats = {name for name, _ in have}, {shape for _, shape in have}
        for name, shape in structures.formed(record):
            exact += name in names
            connectivity += shape in flats
        if mine is not None:
            sizes.append(len(names - {name for name, _ in given}))
    return {"arm": arm, "median_size": statistics.median(sizes) if sizes else 0, "exact": exact,
            "connectivity": connectivity, **({} if dollars is None else {"dollars": round(dollars, 2)})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replies", type=Path, default=paths.RESULTS / "run_2026-12-15" / "oprd_imp" / "replies")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    data = structures.dataset()
    made = json.loads((paths.OPRD_WORK / "pools.json").read_text(encoding="utf-8"))
    templates = {identifier: entry["templates"] for identifier, entry in made.items()}
    pool = {identifier: entry["pool"] for identifier, entry in made.items()}
    scheme_only, scheme_dollars = replies(args.replies / "scheme_only")
    app_prompt, app_dollars = replies(args.replies / "app_prompt")
    rows = [
        row("Drawn species only", data, {}),
        row("First-round templates", data, templates),
        row("Fable 5.2 alone (scheme-only)", data, scheme_only, scheme_dollars),
        row("Template bank", data, pool),
        row("Template bank + Fable 5.2 (Shift Happens)", data,
            {identifier: pool[identifier] + app_prompt.get(identifier, []) for identifier in data}, app_dollars),
    ]
    total = sum(len(structures.formed(record)) for record in data.values())
    result = {"environment": paths.environment(), "reactions": len(data),
              "reactions_asked": len(scheme_only), "formed_impurities": total, "arms": rows}

    base = rows[1]["exact"]
    print(f"{'arm':44s}{'size':>6s}{'exact':>14s}{'connectivity':>15s}{'vs. templates':>15s}{'US$':>8s}")
    for entry in rows:
        share = "".join(f"{entry[name]:>7d} ({entry[name] / total:5.1%})" for name in ("exact", "connectivity"))
        gain = f"{entry['exact'] / base - 1:+.0%}" if entry["exact"] > base else ""
        cost = f"{entry['dollars']:.2f}" if "dollars" in entry else ""
        print(f"{entry['arm']:44s}{entry['median_size']:>6g}{share}{gain:>14s}{cost:>8s}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
