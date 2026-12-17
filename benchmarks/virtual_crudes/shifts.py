"""Shifts for the species of a simulated mixture, and the check that keeps a scored species out of the app's own data.

  truth(smiles)         NMRNet's shifts for every C-H and every carbon, symmetry-equivalent atoms averaged. The app
                        predicts with CSP5 (NMRNet only for boron), so these are not the app's own numbers.
  in_app_data(smiles)   which of the app's sources hold the structure: its stored measured shifts, its index of
                        patent molecules.
"""
import json
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

HOME = paths.WORK / "shifts"
RUNTIME = paths.PREDICTION
NET_CACHE, DATA_CACHE = HOME / "nmrnet_cache.json", HOME / "app_data_keys.json"
_net = None


def ik14(smiles):
    mol = Chem.MolFromSmiles(smiles or "")
    try:
        return Chem.MolToInchiKey(mol)[:14] if mol is not None and mol.GetNumAtoms() else ""
    except Exception:
        return ""


def nmrnet(smiles_list):
    """{smiles: {"h": {atom: ppm}, "c": {atom: ppm}} or None}, atoms numbered as Chem.MolFromSmiles(smiles); cached."""
    global _net
    cache = json.loads(NET_CACHE.read_text(encoding="utf-8")) if NET_CACHE.exists() else {}
    todo = [s for s in dict.fromkeys(smiles_list) if s not in cache]
    if todo:
        paths.use_app()
        HOME.mkdir(parents=True, exist_ok=True)
        from reactionnmr.adapters.nmrnet import NMRNetAdapter, normalize_structure
        _net = _net or NMRNetAdapter(root=RUNTIME)
        for count, text in enumerate(todo):
            cache[text] = None
            try:
                record = normalize_structure(text)
                mine, theirs = Chem.MolFromSmiles(text), Chem.RemoveHs(Chem.MolFromMolBlock(record.molblock, removeHs=False))
                match = mine.GetSubstructMatch(theirs) if theirs.GetNumAtoms() == mine.GetNumAtoms() else ()
                request, expected, _ = _net.prepare({"molblock": record.molblock, "identity_key": record.identity_key}, "CDCl3")
                with tempfile.TemporaryDirectory() as folder:
                    result = _net.run(request, expected, folder, threading.Event())
                if match and expected["source_atom_count"] == len(match):
                    values = {"h": {}, "c": {}}
                    for row in result["per_atom_shifts"]:
                        if row["shift_ppm"] is None:
                            continue
                        source = row["source_atom_index"] if row["source_atom_index"] is not None else row["generated_hydrogen_parent"]
                        values["h" if row["atomic_number"] == 1 else "c"].setdefault(match[int(source)], []).append(row["shift_ppm"])
                    ranks = list(Chem.CanonicalRankAtoms(mine, breakTies=False))
                    out = {}
                    for slot in ("h", "c"):
                        by_class = {}
                        for atom, found in values[slot].items():
                            by_class.setdefault(ranks[atom], []).extend(found)
                        out[slot] = {str(atom): float(np.mean(by_class[ranks[atom]])) for atom in values[slot]}
                    cache[text] = out
            except Exception as error:
                cache[text] = None
                cache.setdefault("_refused", {})[text] = f"{type(error).__name__}: {str(error)[:120]}"
            if count % 20 == 19:
                NET_CACHE.write_text(json.dumps(cache), encoding="utf-8")
        NET_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return {s: cache.get(s) for s in smiles_list}


_keys = None


def in_app_data(smiles):
    """Names of the app's sources that hold this structure (first block of the InChIKey), [] when none does."""
    global _keys
    if _keys is None:
        if not DATA_CACHE.exists():
            paths.use_app()
            HOME.mkdir(parents=True, exist_ok=True)
            from reactionnmr import compound_lookup, reported
            # CSP5's training lists (Zenodo 23668018) were checked when the compositions were drawn (2026-12-09), not here
            json.dump({"stored measured shifts": sorted(reported.table()),
                       "index of patent molecules": sorted({ik14(s) for s in compound_lookup.library()["smiles"]} - {""}),
                       }, open(DATA_CACHE, "w"))
        _keys = {name: set(values) for name, values in json.load(open(DATA_CACHE)).items()}
    key = ik14(smiles)
    return [name for name, values in _keys.items() if key in values]


def truth(smiles):
    """(molecule, {C atom: 1H ppm}, {C atom: 13C ppm}, {O/N atom: 1H ppm}, "NMRNet"), or None when NMRNet does not
    give every C-H and every carbon."""
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or not mol.GetNumAtoms():
        return None
    carbons = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6]
    net = nmrnet([smiles])[smiles]
    with_h = [i for i in carbons if mol.GetAtomWithIdx(i).GetTotalNumHs() > 0]
    if not net or any(str(i) not in net["c"] for i in carbons) or any(str(i) not in net["h"] for i in with_h):
        return None
    hetero = {int(a): v for a, v in net["h"].items() if mol.GetAtomWithIdx(int(a)).GetAtomicNum() != 6}
    return mol, {i: net["h"][str(i)] for i in with_h}, {i: net["c"][str(i)] for i in carbons}, hetero, "NMRNet"
