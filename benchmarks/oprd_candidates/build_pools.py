"""Build the app's candidates for the 229 OPRD-Imp reactions: its reaction templates and its candidate pool.

    python benchmarks/oprd_candidates/build_pools.py [--workers 8]

No model is asked. Writes work/oprd/pools.json: for each reaction, "templates" and "pool" (the first 1,000 candidates,
the number the app keeps), each a list of [key, connectivity] in the app's order, every compound once, without the
drawn species.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from rdkit import RDLogger

import structures
from structures import paths

CAP = 1000   # candidates of the pool the app keeps


def build(item: tuple) -> tuple:
    paths.use_app()
    from reactionnmr import candidate_pool
    RDLogger.DisableLog("rdApp.*")
    identifier, record = item
    scheme, given = structures.reaction(record), {name for name, _ in structures.drawn(record)}
    made = {}
    for name, entries, most in (("templates", candidate_pool.checklist_entries(scheme), None),
                                ("pool", candidate_pool.pool(scheme, limit=10 ** 9), CAP)):
        pairs = {found[0]: found for found in map(structures.pair, (entry["smiles"] for entry in entries)) if found}
        made[name] = [found for name_, found in pairs.items() if name_ not in given][:most]
    return identifier, made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    data = structures.dataset()
    pools = {}
    with ProcessPoolExecutor(max_workers=parser.parse_args().workers) as executor:
        for identifier, made in executor.map(build, data.items()):
            pools[identifier] = made
            if len(pools) % 25 == 0 or len(pools) == len(data):
                print(f"{len(pools)} of {len(data)} reactions", flush=True)
    paths.OPRD_WORK.mkdir(parents=True, exist_ok=True)
    (paths.OPRD_WORK / "pools.json").write_text(json.dumps(pools), encoding="utf-8")
    print(f"wrote {paths.OPRD_WORK / 'pools.json'}")


if __name__ == "__main__":
    main()
