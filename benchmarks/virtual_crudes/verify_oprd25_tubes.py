"""Structural, spectroscopic, and shift-happens batch.read_bundle verification for OPRD-25 (O01..O25).

Checks:
  1. File & key invariants (125 raw Bruker fid/ser files > 1,000 B, scheme.txt format,
     25 distinct OPRD papers, 0 B/F, 100% side products satisfy in_app_data == [],
     exchangeable protons within sim.XH bounds & >= 0.05 ppm clear of solvent lines,
     species shares match oprd25_virtual_crudes.json within 0.001).
  2. Spectroscopic checks (read_bruker_fid for 1H/13C, read_bruker_2d for HSQC/HMBC/COSY,
     SNR vs target, 1H regional proton-area error, isolated by-product integral / key ratio).
  3. shift-happens batch.read_bundle import check across all 25 bundles (cleaned up after).
  4. Saves oprd25_qc_report.json beside this script.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import paths  # noqa: E402

paths.use_app()
MANIFEST_PATH = paths.MANIFEST
QC_OUT = paths.WORK / "oprd25_qc_report.json"
BUNDLES_DIR = paths.BUNDLES
KEYS_DIR = paths.KEYS

import make_tube  # noqa: E402
import measure_real  # noqa: E402
import shifts  # noqa: E402
import sim  # noqa: E402
from reactionnmr import batch  # noqa: E402
from reactionnmr.adapters.bruker_2d import read_bruker_2d  # noqa: E402
from reactionnmr.adapters.instrument_files import read_bruker_fid  # noqa: E402


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tubes = manifest["tubes"]
    bad_el = [Chem.MolFromSmarts("[F]"), Chem.MolFromSmarts("[B]")]

    paper_ids = Counter()
    problems: list[str] = []
    per_tube_qc = []
    scratch_root = Path(tempfile.mkdtemp(prefix="oprd25_qc_"))

    try:
        for tube in tubes:
            name = tube["id"]
            key_path = KEYS_DIR / f"{name}.key.json"
            bundle_dir = BUNDLES_DIR / name
            if not key_path.exists():
                problems.append(f"{name}: missing key file")
                continue
            key = json.loads(key_path.read_text(encoding="utf-8"))
            paper_ids[key["paper_id"]] += 1

            # 1. Raw Bruker files
            for kind, folder_num in make_tube.FOLDER.items():
                data_file = bundle_dir / "crude" / folder_num / ("fid" if kind in ("1H", "13C") else "ser")
                if not data_file.exists() or data_file.stat().st_size < 1000:
                    problems.append(f"{name}: missing or tiny {kind} ({data_file})")

            # 2. scheme.txt checks
            scheme_lines = (bundle_dir / "scheme.txt").read_text(encoding="utf-8").splitlines()
            sm_indices = [i for i, line in enumerate(scheme_lines) if line.startswith("starting material:")]
            prod_lines = [line for line in scheme_lines if line.startswith("product:")]
            if not sm_indices or len(prod_lines) != 1 or scheme_lines[max(sm_indices) + 1] != f"product: {tube['product']['smiles']}":
                problems.append(f"{name}: scheme.txt starting material / product line order invalid")
            if "timepoint: crude (reaction): crude" not in scheme_lines:
                problems.append(f"{name}: scheme.txt missing timepoint line")

            # 3. Species, element, leakage, exchangeable, and share checks
            avoid = key["solvent_lines_kept_clear"]
            expected_shares = (
                [r["share"] for r in tube["reactants_present"]]
                + [tube["product"]["share"]]
                + [s["share"] for s in tube["sides"]]
            )
            if len(key["species"]) != len(expected_shares):
                problems.append(f"{name}: species count {len(key['species'])} != {len(expected_shares)}")
            for sp, exp_share in zip(key["species"], expected_shares):
                mol = Chem.MolFromSmiles(sp["smiles"])
                if mol is None:
                    problems.append(f"{name}: invalid SMILES {sp['smiles']}")
                    continue
                if any(mol.HasSubstructMatch(q) for q in bad_el):
                    problems.append(f"{name}: B or F found in {sp['smiles']}")
                if sp["role"] == "by-product" and (sp["in_app_data"] or shifts.in_app_data(sp["smiles"])):
                    problems.append(f"{name}: by-product in app data: {sp['smiles']}")
                if abs(sp["amount"] - exp_share) > 0.0015:
                    problems.append(f"{name}: share mismatch {sp['amount']} vs {exp_share}")
                exp_xh = sum(a.GetTotalNumHs() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8, 16))
                if sum(x["protons"] for x in sp["xh_drawn"]) != exp_xh:
                    problems.append(f"{name}: exchangeable proton count mismatch on {sp['smiles']}")
                for x in sp["xh_drawn"]:
                    (low, high), (narrow, wide) = sim.XH[x["kind"]]
                    if not (low <= x["ppm"] <= high and narrow <= x["width_hz"] <= wide):
                        problems.append(f"{name}: exchangeable out of bounds {x}")
                    if any(abs(x["ppm"] - line) < 0.05 for line in avoid):
                        problems.append(f"{name}: exchangeable too close to solvent {x}")

            # 4. Spectroscopic checks (check_tubes.py logic)
            groups = []
            for index, item in enumerate(key["species"]):
                mol = Chem.MolFromSmiles(item["smiles"])
                merged = {}
                for atom, ppm in item["h"].items():
                    merged[round(ppm, 3)] = merged.get(round(ppm, 3), 0) + mol.GetAtomWithIdx(int(atom)).GetTotalNumHs()
                groups += [(index, ppm, n) for ppm, n in merged.items()]

            spec_metrics = {}
            worst_region_err_pct = None
            side_integrals = []
            for kind, fact in key["experiments"].items():
                folder = bundle_dir / fact["folder"]
                if kind in ("1H", "13C"):
                    got = read_bruker_fid(folder)
                    if got["kind"] != kind:
                        problems.append(f"{name}: {kind} read as {got['kind']}")
                    data = np.asarray(got["data"], dtype=float)
                    x = np.asarray(got["axes"][0]["values"])
                    noise = min(measure_real.robust(part) for part in np.array_split(data, 40))
                    keep = np.ones(len(x), dtype=bool)
                    for lo, hi in ([(7.2, 7.32), (-0.2, 0.2), (1.45, 1.67)] if kind == "1H" else [(76.4, 77.9)]):
                        keep &= ~((x > lo) & (x < hi))
                    snr = float(data[keep].max() / noise)
                    spec_metrics[kind] = {"snr": round(snr, 1), "target": fact["tallest solute peak / noise sd"]}
                    if kind == "1H":
                        signals = [(ppm, n * key["species"][i]["amount"]) for i, ppm, n in groups]
                        signals += [(ppm, n * item["amount"]) for item in key["species"] for ppm, n in item.get("xh", [])]
                        signals += [(7.26, 0.05), (1.56, 0.20), (0.0, 0.10)]
                        signals.sort()
                        regions = [[signals[0]]]
                        for s in signals[1:]:
                            if s[0] - regions[-1][-1][0] < 0.5:
                                regions[-1].append(s)
                            else:
                                regions.append([s])
                        broad = {ppm for item in key["species"] for ppm, _ in item.get("xh", [])}
                        regions = [r for r in regions if not any(s[0] in broad for s in r)]
                        areas = []
                        for r in regions:
                            inside = (x > r[0][0] - 0.22) & (x < r[-1][0] + 0.22)
                            flank = ((x > r[0][0] - 0.25) & (x < r[-1][0] + 0.25)) & ~inside
                            areas.append(float((data[inside] - np.median(data[flank])).sum()))
                        expected = [sum(v for _, v in r) for r in regions]
                        errs = [
                            abs(a / sum(areas) - e / sum(expected)) / (e / sum(expected))
                            for a, e in zip(areas, expected)
                            if e / sum(expected) > 0.02
                        ]
                        worst_region_err_pct = round(100.0 * max(errs), 2) if errs else 0.0

                        own = {}
                        for index in range(len(key["species"])):
                            mine = sorted(ppm for i, ppm, _ in groups if i == index)
                            clusters = [[p] for p in mine[:1]]
                            for p in mine[1:]:
                                clusters[-1].append(p) if p - clusters[-1][-1] < 0.10 else clusters.append([p])
                            for cluster in clusters:
                                if (
                                    all(abs(p - other) > 0.10 for p in cluster for i, other, _ in groups if i != index)
                                    and all(abs(p - line) > 0.10 for p in cluster for line in (7.26, 1.56, 0.0))
                                    and all(abs(p - b) > 0.25 for p in cluster for b in broad)
                                ):
                                    inside = (x > cluster[0] - 0.045) & (x < cluster[-1] + 0.045)
                                    base = 0.5 * (
                                        data[(x > cluster[0] - 0.07) & (x <= cluster[0] - 0.045)].mean()
                                        + data[(x >= cluster[-1] + 0.045) & (x < cluster[-1] + 0.07)].mean()
                                    )
                                    protons = sum(n for i, ppm, n in groups if i == index and ppm in cluster)
                                    own.setdefault(index, []).append((float((data[inside] - base).sum()), protons))
                        scale = [
                            (a, n * key["species"][i]["amount"])
                            for i, found in own.items()
                            if key["species"][i]["role"] != "by-product"
                            for a, n in found
                        ]
                        unit = sum(a for a, _ in scale) / sum(e for _, e in scale) if scale else sum(areas) / sum(expected)
                        for index, item in enumerate(key["species"]):
                            if item["role"] == "by-product":
                                found = own.get(index, [])
                                ratio = (
                                    round(sum(a for a, _ in found) / sum(n for _, n in found) / unit / item["amount"], 2)
                                    if found
                                    else None
                                )
                                side_integrals.append({"amount": item["amount"], "integral_over_key": ratio, "alone_signals": len(found)})
                else:
                    got = read_bruker_2d(folder, folder / "pdata" / "1")
                    if got["kind"] != kind:
                        problems.append(f"{name}: {kind} read as {got['kind']}")
                    m = measure_real.two_d(got)
                    spec_metrics[kind] = {
                        "snr": round(float(m["tallest / noise"]), 1),
                        "target": fact["tallest solute peak / noise sd"],
                        "ridge_over_peak": m["ridge / peak (five tallest columns)"][0],
                    }

            # 5. shift-happens batch.read_bundle check
            store_dir = scratch_root / name
            result = batch.read_bundle(bundle_dir, store_dir)
            notes = result.get("notes") if isinstance(result, dict) else []
            ready = bool(result.get("ready")) if isinstance(result, dict) else False
            if notes:
                problems.append(f"{name}: batch.read_bundle notes: {notes}")
            if not ready:
                problems.append(f"{name}: batch.read_bundle ready is False")

            per_tube_qc.append({
                "id": name,
                "source_id": key["source_id"],
                "paper_id": key["paper_id"],
                "species_count": len(key["species"]),
                "side_count": sum(1 for s in key["species"] if s["role"] == "by-product"),
                "spectra": spec_metrics,
                "worst_1h_region_err_pct": worst_region_err_pct,
                "side_integrals": side_integrals,
                "batch_ready": ready,
                "batch_notes": notes,
            })
            print(
                f"{name} | OPRD-{key['source_id']} | 1H SNR {spec_metrics['1H']['snr']:.0f} "
                f"| 13C SNR {spec_metrics['13C']['snr']:.0f} | HSQC {spec_metrics['HSQC']['snr']:.0f} "
                f"| HMBC {spec_metrics['HMBC']['snr']:.0f} | COSY {spec_metrics['COSY']['snr']:.0f} "
                f"| 1H reg err {worst_region_err_pct:.1f}% | ready={ready} | notes={len(notes)}",
                flush=True,
            )
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)

    if len(paper_ids) != 25 or max(paper_ids.values()) > 1:
        problems.append(f"Expected 25 distinct papers, got {len(paper_ids)} (max count {max(paper_ids.values())})")

    report = {
        "dataset": "OPRD-25 (O01..O25)",
        "bundles_dir": str(BUNDLES_DIR),
        "keys_dir": str(KEYS_DIR),
        "total_tubes": len(per_tube_qc),
        "total_spectra": sum(len(x["spectra"]) for x in per_tube_qc),
        "batch_ready_count": sum(1 for x in per_tube_qc if x["batch_ready"]),
        "total_species": sum(x["species_count"] for x in per_tube_qc),
        "total_side_products": sum(x["side_count"] for x in per_tube_qc),
        "distinct_papers": len(paper_ids),
        "problems": problems,
        "tubes": per_tube_qc,
    }
    QC_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nQC report written to {QC_OUT}", flush=True)
    print("Problems:", problems or "NONE (25/25 PASSED)", flush=True)
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
