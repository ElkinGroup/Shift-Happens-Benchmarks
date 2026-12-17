"""Build the 25 simulated mixtures O01-O25 from their compositions: raw Bruker data of five spectra (1H, 13C, HSQC,
HMBC, COSY) and scheme.txt for each under data/bundles/oprd25/, and the answer keys under keys/.

    python data/fetch.py oprd                 (OPRD-Imp: the reactants and reagents of each scheme)
    python build_oprd25_tubes.py

Compositions and seed: oprd25_virtual_crudes.json. Shifts of every species: NMRNet (shifts.py), run from the app's
prediction runtime. No model is asked and nothing is billed.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import paths  # noqa: E402

paths.use_app()
MANIFEST_PATH = paths.MANIFEST
OPRD_JSON = paths.OPRD_IMP
BUNDLES_DIR = paths.BUNDLES
KEYS_DIR = paths.KEYS

import make_tube  # noqa: E402
import rawfiles  # noqa: E402
import shifts  # noqa: E402
import sim  # noqa: E402

def parse_oprd_reactants_reagents(rec: dict) -> tuple[list[str], list[str]]:
    """The organic reactants of an OPRD-Imp record (fragments with carbon, three heavy atoms or more) and its reagents."""
    rms = []
    extra_reagents = list(rec.get("reagents") or []) + list(rec.get("solvents") or [])
    for rsmi in rec.get("reactants") or []:
        m = Chem.MolFromSmiles(rsmi or "")
        if m is None:
            continue
        org = [
            f for f in Chem.GetMolFrags(m, asMols=True)
            if any(a.GetAtomicNum() == 6 for a in f.GetAtoms()) and f.GetNumHeavyAtoms() >= 3
        ]
        if not org:
            extra_reagents.append(rsmi)
            continue
        for f in org:
            rms.append(Chem.MolToSmiles(f))
    rms = list(dict.fromkeys(rms))
    reags = [s for s in dict.fromkeys(extra_reagents) if s and s.strip() and s not in rms]
    return rms, reags


def main() -> None:
    t0 = time.time()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    oprd = json.loads(OPRD_JSON.read_text(encoding="utf-8"))
    seed = int(manifest["seed"])
    tubes = manifest["tubes"]
    print(f"Loaded {len(tubes)} tubes from {MANIFEST_PATH.name} (seed={seed})", flush=True)

    # 1. Batch pre-check and cache shifts across all unique species
    all_smiles: list[str] = []
    for tube in tubes:
        for r in tube["reactants_present"]:
            all_smiles.append(r["smiles"])
        all_smiles.append(tube["product"]["smiles"])
        for s in tube["sides"]:
            all_smiles.append(s["smiles"])
    unique_smiles = list(dict.fromkeys(all_smiles))
    print(f"Batch pre-caching NMRNet shifts for {len(unique_smiles)} unique species...", flush=True)
    shifts.nmrnet(unique_smiles)
    print(f"NMRNet cache ready in {time.time() - t0:.1f}s. Verifying shifts.truth + exchangeable...", flush=True)

    failed = []
    for number, tube in enumerate(tubes, 1):
        rec = oprd[tube["source_id"]]
        all_reactants, all_reagents = parse_oprd_reactants_reagents(rec)
        avoid = sim.solvent_lines(all_reactants + all_reagents)
        test_rng = np.random.default_rng([seed, number])
        tube_smis = (
            [r["smiles"] for r in tube["reactants_present"]]
            + [tube["product"]["smiles"]]
            + [s["smiles"] for s in tube["sides"]]
        )
        for smi in tube_smis:
            got = shifts.truth(smi)
            if got is None:
                failed.append((tube["id"], tube["source_id"], smi, "shifts.truth returned None"))
                continue
            mol = got[0]
            try:
                sim.exchangeable(mol, test_rng, avoid)
            except Exception as exc:
                failed.append((tube["id"], tube["source_id"], smi, f"exchangeable failed: {exc}"))

    if failed:
        print("PRE-CHECK FAILURES:", flush=True)
        for item in failed:
            print(" ", item, flush=True)
        raise SystemExit(1)
    print("Pre-check PASSED: 100% of species across O01..O25 have complete shifts and exchangeable protons.", flush=True)

    # 2. Build all 25 mixtures
    BUNDLES_DIR.mkdir(parents=True, exist_ok=True)
    KEYS_DIR.mkdir(parents=True, exist_ok=True)
    setting = make_tube.SETTING

    for number, tube in enumerate(tubes, 1):
        t_tube = time.time()
        name = tube["id"]
        rec = oprd[tube["source_id"]]
        all_reactants, all_reagents = parse_oprd_reactants_reagents(rec)

        # Verify reactant set matches manifest
        manifest_r = {r["smiles"] for r in tube["reactants_present"]} | {r["smiles"] for r in tube["reactants_evaporated"]}
        if set(all_reactants) != manifest_r:
            raise ValueError(f"{name}: reactant mismatch {set(all_reactants)} != {manifest_r}")

        rng = np.random.default_rng([seed, number])
        noise_rng = np.random.default_rng([seed, number, ord("T")])
        avoid = sim.solvent_lines(all_reactants + all_reagents)

        # Compute exact normalized amounts summing to 1.0 (matching manifest share to 3 decimals)
        entries_meta = []
        for r in tube["reactants_present"]:
            entries_meta.append(("starting material", r["smiles"], None, None, float(r["raw_amount"])))
        entries_meta.append(("product", tube["product"]["smiles"], None, None, float(tube["product"]["raw_amount"])))
        for s in tube["sides"]:
            entries_meta.append(("by-product", s["smiles"], s["rule"], s["app_tier"], float(s["raw_amount"])))
        total_raw = sum(x[4] for x in entries_meta)

        present = []
        for role, smi, rule, app_tier, raw_amt in entries_meta:
            mol, h, c, _, source = shifts.truth(smi)
            parts = make_tube.unit_parts(mol, h, c, rng, avoid)
            amount = raw_amt / total_raw
            item = {
                "role": role,
                "smiles": Chem.MolToSmiles(mol),
                "rule": rule,
                "app_tier": app_tier,
                "shifts_from": source,
                "in_app_data": shifts.in_app_data(smi),
                "parts": parts,
                "xh": [(x["ppm"], float(x["protons"])) for x in parts["xh"]],
                "xh_drawn": parts["xh"],
                "h": {str(k): round(v, 3) for k, v in h.items()},
                "c": {str(k): round(v, 2) for k, v in c.items()},
            }
            present.append((item, amount))

        phases = {kind: float(rng.uniform(10, 18)) for kind in make_tube.FOLDER}
        folder = BUNDLES_DIR / name
        if folder.exists():
            shutil.rmtree(folder)

        facts = {}
        for kind in setting["experiments"]:
            where = folder / "crude" / make_tube.FOLDER[kind]
            target = make_tube.TARGET[kind] / setting["noise"]
            if kind in make_tube.ONE_D:
                one = make_tube.ONE_D[kind]
                if kind == "1H":
                    solute = sum(amount * item["parts"]["1H"] for item, amount in present)
                    extra = make_tube.fine_fid(make_tube.SOLVENT_1H, "1H")
                else:
                    lines = [
                        (ppm, amount * height, width)
                        for item, amount in present
                        for ppm, height, width in item["parts"]["13C"]
                    ]
                    solute = make_tube.fine_fid(lines, "13C")
                    tallest = max(height for _, height, _ in lines)
                    extra = make_tube.fine_fid(
                        [(77.16 + d * 32.0 / make_tube.C_MHZ, 4 * tallest, 1.0) for d in (-1, 0, 1)],
                        "13C",
                    )
                solute, extra = rawfiles.filtered(solute, True)[0], rawfiles.filtered(extra, True)[0]
                sd = make_tube.noise_1d(solute, kind, target)
                fid = solute + extra + noise_rng.normal(0, sd, one["points"]) + 1j * noise_rng.normal(0, sd, one["points"])
                rawfiles.write_1d(
                    where, fid, nucleus=kind, bf=one["bf"], carrier_ppm=one["carrier"],
                    sw_hz=one["sw"], size=one["size"], pulse_program=one["program"],
                    scans=one["scans"], delay=one["delay"], phase_deg=phases[kind],
                    decoupled=(kind == "13C"),
                )
            else:
                peaks = [
                    (a, b, amount * height)
                    for item, amount in present
                    for a, b, height in item["parts"][kind]
                ]
                a, b, height = (np.array(column) for column in zip(*peaks))
                width_a = 12.0 / make_tube.H_MHZ
                width_b = 1.5 * make_tube.AXES[kind]["f1_sw"] / make_tube.AXES[kind]["increments"]
                overlap = np.exp(
                    -4 * np.log(2)
                    * (((a[:, None] - a[None, :]) / width_a) ** 2 + ((b[:, None] - b[None, :]) / width_b) ** 2)
                )
                tallest = float(np.abs(overlap @ height).max())
                if kind == "HSQC":
                    peaks.append((7.26, 77.2, 0.03 * tallest))
                if kind == "COSY":
                    peaks += [(ppm, ppm, worth) for ppm, worth, _ in make_tube.SOLVENT_1H]
                sd = tallest * make_tube.K2D[kind] / target
                rawfiles.write_2d(
                    where, kind, peaks, noise_rng, noise=sd,
                    t1_amplitude=make_tube.JITTER[kind],
                    t1_phase_deg=float(np.rad2deg(make_tube.JITTER[kind])),
                    phase_deg=phases[kind],
                    **make_tube.AXES[kind],
                )
            facts[kind] = {"folder": f"crude/{make_tube.FOLDER[kind]}", "tallest solute peak / noise sd": target}

        # Separate SMILES reagents from any non-SMILES reagent text so batch.read_bundle parses cleanly
        smiles_reagents = []
        text_reagents = []
        for s in all_reagents:
            if " " not in s and Chem.MolFromSmiles(s) is not None:
                smiles_reagents.append(s)
            else:
                text_reagents.append(s)

        cond_str = "crude after work-up and evaporation of the reaction solvent; NMR solvent CDCl3"
        if text_reagents:
            cond_str += f"; additional reagents: {', '.join(text_reagents)}"

        scheme_lines = [f"name: {name}", f"conditions: {cond_str}"]
        scheme_lines += [f"starting material: {s}" for s in all_reactants]
        scheme_lines += [f"product: {tube['product']['smiles']}"]
        scheme_lines += [f"reagent: {s}" for s in smiles_reagents]
        scheme_lines += ["timepoint: crude (reaction): crude"]
        (folder / "scheme.txt").write_text("\n".join(scheme_lines) + "\n", encoding="utf-8")

        key = {
            "name": name,
            "reaction_number": number,
            "setting": "T",
            "setting_values": setting,
            "patent": f"OPRD-{tube['source_id']}",
            "source_id": tube["source_id"],
            "paper_id": tube["paper_id"],
            "step": tube["step"],
            "doi": tube["doi"],
            "reaction_class": tube["class"],
            "year": "",
            "stated_yield": f"{100 * tube['product']['raw_amount']:.1f}%",
            "withheld_product": tube["product"]["smiles"],
            "product_drawn": True,
            "experiments": facts,
            "t1_jitter": make_tube.JITTER,
            "solvent_lines_kept_clear": avoid,
            "evaporated": [
                {"role": "starting material", "smiles": e["smiles"], "heavy_atoms": e["heavy_atoms"]}
                for e in tube["reactants_evaporated"]
            ],
            "species": [
                dict({k: v for k, v in item.items() if k != "parts"}, amount=round(amount, 4), share=round(amount, 3))
                for item, amount in present
            ],
        }
        (KEYS_DIR / f"{name}.key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
        print(
            f"{name} | OPRD-{tube['source_id']} (paper {tube['paper_id']}) | "
            f"{len(present)} species ({len(tube['sides'])} sides) | "
            f"{time.time() - t_tube:.1f}s",
            flush=True,
        )

    print(f"\nBuilt all {len(tubes)} OPRD-25 bundles and keys in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
