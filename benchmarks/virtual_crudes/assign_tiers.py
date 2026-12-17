"""Where the app's candidate rules place each side product of the 25 simulated mixtures: its `app_tier`.

    python assign_tiers.py            # the tiers with the app in use, and how they differ from the stored ones
    python assign_tiers.py --write    # also stores them in oprd25_virtual_crudes.json and keys/<mixture>.key.json

The app is given the scheme every arm is given (keys/<mixture>.scheme.txt) and no spectra. A side product is on the
"ticked checklist" if the app's reaction checklist lists it ticked, on the "wider checklist" if the checklist lists it
unticked, in the "pool (1,000 cap)" if it is among the first 1,000 structures of the candidate pool (the number the
app keeps), and "out of pool" otherwise. Structures are matched by constitution, as the scorer matches them. The
tiers follow the app's rules, so they belong to the app version in use. No model is asked; about two minutes.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import paths  # noqa: E402
import scoring as rs  # noqa: E402
from score_oprd25 import TIERS  # noqa: E402

PARTS = {"starting material": "reactants", "reagent": "reagents", "product": "products"}


def scheme_of(name: str) -> dict:
    """The reaction of keys/<mixture>.scheme.txt in the form the app's generators take."""
    scheme = {part: [] for part in PARTS.values()}
    for line in (paths.KEYS / f"{name}.scheme.txt").read_text(encoding="utf-8").splitlines():
        role, _, smiles = line.partition(":")
        if role in PARTS:
            scheme[PARTS[role]].append(smiles.strip())
    return scheme


def tiers_of(name: str, smiles: list[str]) -> list[str]:
    """The tier of each structure under the scheme of one mixture."""
    from reactionnmr import candidate_pool
    from reactionnmr.reaction_candidates import reaction_checklist

    scheme = scheme_of(name)
    checklist = reaction_checklist(scheme)["candidates"]
    ticked = {rs.ik14(item["smiles"]) for item in checklist if item["suggested"]}
    listed = {rs.ik14(item["smiles"]) for item in checklist}
    pool = {rs.ik14(entry["smiles"]) for entry in candidate_pool.pool(scheme, candidate_pool.POOL_SIZE)}
    return [TIERS[0] if key in ticked else TIERS[1] if key in listed else TIERS[2] if key in pool else TIERS[3]
            for key in map(rs.ik14, smiles)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="store the tiers in the compositions file and the keys")
    write = parser.parse_args().write
    paths.use_app()
    manifest = json.loads(paths.MANIFEST.read_text(encoding="utf-8"))
    for tube in manifest["tubes"]:
        sides = tube["sides"]
        for side, tier in zip(sides, tiers_of(tube["id"], [side["smiles"] for side in sides])):
            if tier != side["app_tier"]:
                print(f"{tube['id']}: {side['app_tier']} -> {tier}  {side['smiles']}")
                side["app_tier"] = tier
    counts = Counter(side["app_tier"] for tube in manifest["tubes"] for side in tube["sides"])
    print(f"app {paths.environment()['app']}: " + ", ".join(f"{counts[tier]} {tier}" for tier in TIERS)
          + "; stored: " + ", ".join(f"{manifest['tier_counts'][tier]} {tier}" for tier in TIERS))
    if not write:
        return
    manifest["tier_counts"] = {tier: counts[tier] for tier in TIERS}
    paths.MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for tube in manifest["tubes"]:
        path = paths.KEYS / f"{tube['id']}.key.json"
        key = json.loads(path.read_text(encoding="utf-8"))
        in_key = [species for species in key["species"] if species["role"] == "by-product"]
        for species, side in zip(in_key, tube["sides"], strict=True):
            if rs.ik14(species["smiles"]) != rs.ik14(side["smiles"]):
                raise SystemExit(f"{path.name}: {species['smiles']} is not {side['smiles']} of the compositions file")
            species["app_tier"] = side["app_tier"]
        path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"stored in {paths.MANIFEST.name} and {len(manifest['tubes'])} keys")


if __name__ == "__main__":
    main()
