"""Ask Claude Fable 5.2 for the likely impurities of the 136 OPRD-Imp reactions in which an impurity formed.
EVERY CALL IS BILLED: about US$6 for scheme_only and US$11 for app_prompt.

    python benchmarks/oprd_candidates/ask_model.py scheme_only
    python benchmarks/oprd_candidates/ask_model.py app_prompt

scheme_only  one sentence and the reaction as drawn
app_prompt   the question of app_prompt.txt, this benchmark's prompt file (at most 15 structures; it opens as the
             app's own request for further candidates does), sent with no spectrum: the reaction, then its drawn
             species and the suggested entries of the app's templates as the compounds already listed

Each question is one user message to claude-fable-5-2 at medium effort, at most 32,000 tokens, no tools, sent with the
key stored in the app. A reply is written to work/oprd/replies/<arm>/<reaction>.json with the question as sent and
the tokens billed; a reaction that has a reply is not asked again.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rdkit import Chem, RDLogger

import structures
from structures import paths

SCHEME_ONLY = """\
A chemist runs the reaction below. Which impurities and side products are most likely to form in this step?

Starting materials: {reactants}
Reagents: {reagents}
Intended product: {product}

Reply with a JSON list of SMILES and nothing else: one complete molecule each, most likely first, at most {most}, \
none of the compounds given above.
"""
APP_PROMPT = (Path(__file__).with_name("app_prompt.txt")).read_text(encoding="utf-8")


def scheme_only(record: dict) -> str:
    return SCHEME_ONLY.format(reactants=" . ".join(record["reactants"]) or "none drawn",
                              reagents=" . ".join(record["reagents"]) or "none drawn",
                              product=record["product"], most=structures.MOST)


def app_prompt(record: dict) -> str:
    from reactionnmr.reaction_candidates import reaction_checklist
    scheme, roles = structures.reaction(record), {}
    for part, role in (("products", "product"), ("reagents", "reagent"), ("reactants", "starting material")):
        for smiles in scheme[part]:
            roles.setdefault(Chem.CanonSmiles(smiles), role)
    listed = list(roles)
    for candidate in reaction_checklist(scheme)["candidates"]:
        smiles = Chem.CanonSmiles(candidate["smiles"])
        if candidate["suggested"] and smiles not in listed:
            listed.append(smiles)
    elements = {atom.GetSymbol() for smiles in roles for atom in Chem.MolFromSmiles(smiles).GetAtoms()}
    if "C" in elements:
        elements.add("H")
    lines = [f"C{number}: {smiles}" + (f" ({roles[smiles]})" if smiles in roles else "")
             for number, smiles in enumerate(listed, 1)]
    return (APP_PROMPT.replace("{most}", str(structures.MOST))
            .replace("{elements}", ", ".join(sorted(elements, key=lambda symbol: ({"C": 0, "H": 1}.get(symbol, 2), symbol))))
            .replace("{reactants}", " . ".join(scheme["reactants"]))
            .replace("{reagents}", " . ".join(scheme["reagents"]))
            .replace("{products}", " . ".join(scheme["products"]))
            .replace("{listed}", "\n".join(lines)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arm", choices=["scheme_only", "app_prompt"])
    arm = parser.parse_args().arm
    paths.use_app()
    from reactionnmr import consult
    from reactionnmr.adapters import credentials
    assert (consult.MODEL, consult.EFFORT, consult.MAX_TOKENS) == ("claude-fable-5-2", "medium", 32000)
    RDLogger.DisableLog("rdApp.*")
    key = credentials.get_credential(consult.PROVIDER)
    if not key:
        raise SystemExit("The app holds no API key.")
    folder = paths.OPRD_WORK / "replies" / arm
    folder.mkdir(parents=True, exist_ok=True)
    question = {"scheme_only": scheme_only, "app_prompt": app_prompt}[arm]
    todo = {identifier: question(record) for identifier, record in structures.dataset().items()
            if structures.formed(record) and not (folder / f"{identifier}.json").is_file()}

    def ask(item: tuple) -> str:
        identifier, text = item
        outcome = consult.ask(text, key)
        if outcome["status"] != "answered":
            return f"{identifier}: {outcome['status']}, nothing written"
        (folder / f"{identifier}.json").write_text(json.dumps(
            {"question": text, "reply": outcome["text"], "input_tokens": outcome["input_tokens"],
             "output_tokens": outcome["output_tokens"]}, indent=1) + "\n", encoding="utf-8")
        return f"{identifier}: answered"

    with ThreadPoolExecutor(max_workers=5) as executor:
        for line in executor.map(ask, todo.items()):
            print(line, flush=True)


if __name__ == "__main__":
    main()
