"""Build terpene_mixtures.json, the input of benchmark_next_experiment.py, from the published terpene dataset.

Source: Chaux, Piersanti, Shintu and Yemloul, "NMR Spectra (1H and HSQC) of terpenes", Zenodo 2021,
doi 10.5281/zenodo.4897295 (CC BY 4.0); described in Cherni et al., Faraday Discuss. 2019, 218, 459.
Four pure terpenes and five mixtures of them in CDCl3 at 600 MHz, each with a 1H and an HSQC spectrum.

    python data/fetch.py terpenes
    python benchmarks/followup/build_terpene_mixtures.py [--keep-predictions]

What is done
1. Truth: the dataset's mixing matrix, each row scaled to mole fractions.
2. Axes: the files give frequencies in Hz from 0. The 1H axis of each mixture is placed with residual CHCl3 at
   7.26 ppm, found in that mixture's 1H spectrum; the 13C axis is used as given.
3. HSQC cross-peaks: the app's picker (multispectral.scan_hc) on each mixture's map, without the residual CHCl3
   cross-peak (7.26, 77.2 ppm).
4. Candidates: the four terpenes of the mixtures and eight relatives that are in none of them. Each one's HSQC
   cross-peaks are predicted with CSP5 in CDCl3 through the app, which needs the app's prediction runtime.
   --keep-predictions takes them from the existing file instead.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import scipy.io
from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

paths.use_app()
from reactionnmr import multispectral  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "terpene_mixtures.json"
RAW = paths.DATA / "terpenes" / "Data_bifrost_terpenes_US"
H_MHZ, C_MHZ = 600.0, 150.86
PRESENT = {"limonene": "CC1=CCC(CC1)C(C)=C", "nerol": "CC(C)=CCC/C(C)=C\\CO", "alpha-terpinolene": "CC1=CCC(=C(C)C)CC1",
           "beta-caryophyllene": "C/C1=C\\CCC(=C)[C@H]2CC(C)(C)[C@@H]2CC1"}
ABSENT = {"alpha-humulene": "C/C1=C\\CC(C)(C)/C=C/C/C(C)=C/CC1", "alpha-terpinene": "CC1=CC=C(C(C)C)CC1",
          "alpha-terpineol": "CC1=CCC(CC1)C(C)(C)O", "gamma-terpinene": "CC1=CCC(C(C)C)=CC1", "geraniol": "CC(C)=CCC/C(C)=C/CO",
          "isocaryophyllene": "C/C1=C/CCC(=C)[C@H]2CC(C)(C)[C@@H]2CC1", "linalool": "CC(C)=CCCC(C)(O)C=C", "myrcene": "CC(C)=CCCC(=C)C=C"}


def predicted(name: str, drawn: str) -> dict:
    """One candidate with its predicted HSQC cross-peaks ([1H ppm, 13C ppm]), CSP5 in CDCl3 through the app."""
    from reactionnmr.adapters import csp5
    from reactionnmr.adapters.structures import normalize_structure
    options = StereoEnumerationOptions(tryEmbedding=True, onlyUnassigned=True, unique=True, maxIsomers=8)
    smiles = Chem.MolToSmiles(next(iter(EnumerateStereoisomers(Chem.MolFromSmiles(drawn), options=options))))
    value = normalize_structure(smiles)
    molecule = {"id": name, "molblock": value.molblock, "identity_key": value.identity_key, "atom_ids": list(value.atom_ids)}
    adapter = csp5.LocalCSP5Adapter(root=str(paths.PREDICTION))
    adapter.validate_assets(threading.Event())
    request, expected, _ = adapter.prepare(molecule, "CDCl3")
    work = Path(tempfile.mkdtemp(prefix="csp5-terpene-"))
    try:
        result = adapter.run(request, expected, work / "job", threading.Event())
    finally:
        shutil.rmtree(work, ignore_errors=True)
    source = {"id": name, "molecule_id": name, "bundle": {"resonances": result["resonances"]}}
    return {"id": name, "smiles": smiles, "provider": result["model"],
            "hsqc_signals": [[round(h, 3), round(c, 2)] for h, c in multispectral.hc_signals(molecule, source)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep-predictions", action="store_true", help="take the candidates' predictions from the existing file")
    parser.add_argument("--out", type=Path, default=FIXTURE)
    args = parser.parse_args()
    if not RAW.is_dir():
        raise SystemExit(f"{RAW} not found: run  python data/fetch.py terpenes")
    drawn = {**PRESENT, **ABSENT}
    if args.keep_predictions:
        kept = {c["id"]: c for c in json.loads(FIXTURE.read_text(encoding="utf-8"))["candidates"]}
        candidates = [kept[name] for name in drawn]
    else:
        candidates = [predicted(name, smiles) for name, smiles in drawn.items()]

    one = scipy.io.loadmat(RAW / "Data1D" / "Terpenes_US_1D.mat")
    two = scipy.io.loadmat(RAW / "Data2D" / "Terpenes_US_2D.mat")
    mixing = np.asarray(one["A"], dtype=float)
    truth = mixing / mixing.sum(axis=1, keepdims=True)
    proton_1d = np.ravel(one["xVec"]).astype(float) / H_MHZ
    carbon = np.ravel(two["xVec"]).astype(float) / C_MHZ        # axis 0 of each map
    proton = np.ravel(two["yVec"]).astype(float) / H_MHZ        # axis 1
    experiment = {"dimension": 2, "kind": "HSQC", "isotopes": ["1H", "13C"], "data_hash": "-", "axes": [{"values_hash": "-"}] * 2}

    cases = []
    for number, (row, map_) in enumerate(zip(np.asarray(one["X"], dtype=float), np.asarray(two["X"], dtype=float)), 1):
        window = (proton_1d > 8.0) & (proton_1d < 8.6)          # residual CHCl3 sits near 8.31 on the scale as given
        offset = proton_1d[window][np.argmax(row[window])] - 7.26
        scan = multispectral.scan_hc({**experiment, "id": f"terpenes-{number}"}, [proton - offset, carbon], map_, {"1H": 0.2, "13C": 2.0})
        cases.append({"name": f"Terpenes {number}",
                      "fractions": {name: float(round(truth[number - 1][i], 4)) for i, name in enumerate(PRESENT)},
                      "hsqc": [[round(p["positions"][0], 4), round(p["positions"][1], 4)] for p in scan["peaks"]
                               if not (abs(p["positions"][0] - 7.26) <= 0.06 and abs(p["positions"][1] - 77.2) <= 1.0)]})
        print(f"Terpenes {number}: 1H offset {offset:.4f} ppm, {len(cases[-1]['hsqc'])} cross-peaks")
    out = {"schema": 2, "source": "doi 10.5281/zenodo.4897295 (CC BY 4.0)", "picker": multispectral.SCAN_METHOD,
           "candidates": candidates, "cases": cases}
    args.out.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
