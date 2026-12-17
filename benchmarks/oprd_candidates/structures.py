"""What the three scripts of the candidate benchmark share: the dataset, one key per compound, a model's reply.

The data is OPRD-Imp (Kim et al., arXiv:2611.07488; figshare doi 10.6084/m9.figshare.34075524, CC BY 4.0;
`python data/fetch.py oprd`): 229 process-chemistry reactions with the impurities their authors observed. A reaction
is given to every generator as a chemist would draw it: substrates, reagents and the intended product, no
conditions. The 341 impurities that formed in a step (origin "minor_product") are the ones to find.
"""
from __future__ import annotations

import json
import re
import sys
from functools import cache
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

MOST = 15   # structures one reply may propose
MIRROR = {Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
          Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW}


def dataset() -> dict:
    if not paths.OPRD_IMP.is_file():
        raise SystemExit(f"{paths.OPRD_IMP} is missing. Run: python data/fetch.py oprd")
    return json.loads(paths.OPRD_IMP.read_text(encoding="utf-8"))


@cache
def key(smiles: str) -> str | None:
    """One name for a compound and its mirror image, taken on its largest fragment without charge: salt form, charge
    and handedness are ignored, since NMR in an achiral solvent cannot tell mirror images apart."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    molecule = rdMolStandardize.Uncharger().uncharge(
        max(Chem.GetMolFrags(molecule, asMols=True), key=lambda part: part.GetNumHeavyAtoms()))
    mirror = Chem.Mol(molecule)
    for atom in mirror.GetAtoms():
        if atom.GetChiralTag() in MIRROR:
            atom.SetChiralTag(MIRROR[atom.GetChiralTag()])
    return min(Chem.MolToSmiles(molecule), Chem.MolToSmiles(mirror))


@cache
def flat(name: str) -> str | None:
    """A key without stereochemistry: the compound's connectivity."""
    molecule = Chem.MolFromSmiles(name)
    return molecule and Chem.MolToSmiles(molecule, isomericSmiles=False)


def pair(smiles: str) -> list | None:
    """[key, connectivity] of a structure, the form every candidate list is kept in; None if RDKit cannot read it."""
    name = key(smiles)
    return name and [name, flat(name)]


def reaction(record: dict) -> dict:
    """The reaction as drawn, in the form the app's generators take."""
    return {"reactants": record["reactants"], "reagents": record["reagents"], "products": [record["product"]]}


def drawn(record: dict) -> list:
    pairs = [pair(smiles) for smiles in (*record["reactants"], *record["reagents"], record["product"])]
    return [found for found in pairs if found]


def formed(record: dict) -> list:
    """The impurities that formed in this step."""
    pairs = [pair(impurity["smiles"]) for impurity in record["impurities"] if impurity["origin"] == "minor_product"]
    return [found for found in pairs if found]


def proposed(reply: str, listed=()) -> list[str]:
    """The structures of a model's reply, as canonical SMILES in the order given: every SMILES RDKit can read, each
    once, the first MOST. A reply to the question of app_prompt.txt holds one neutral molecule per entry, so there
    an entry of several molecules, or one already among the ``listed`` compounds, is left out as the app leaves it
    out."""
    of_app = '"structures"' in reply
    if of_app:   # read entry by entry: one reply of the run is not valid JSON as a whole
        entries = [json.loads(f'"{text}"') for text in re.findall(r'"smiles"\s*:\s*"((?:[^"\\]|\\.)*)"', reply)]
    else:        # a JSON list of SMILES, sometimes inside a code fence
        body = re.search(r"\[.*\]", reply, re.S)
        entries = [entry for entry in json.loads(body.group()) if isinstance(entry, str)] if body else []
    kept = []
    for written in entries:
        molecule = Chem.MolFromSmiles(written.strip()) if written.strip() else None
        if molecule is None or not molecule.GetNumAtoms():
            continue
        smiles = Chem.MolToSmiles(molecule)
        if smiles in kept or of_app and ("." in smiles or smiles in listed):
            continue
        kept.append(smiles)
    return kept[:MOST]
