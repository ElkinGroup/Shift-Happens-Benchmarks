"""One scorer for every arm: which key species an arm named with confidence, and whether it quantified them.

Every arm is scored by the word a user is shown. Structures are matched by constitution (first block of the InChIKey).
A species is verified when it is named at "certain"/"probable" (the app: "Found"/"Likely") and its mole share is within
a factor of two of the truth. Shares are taken over the species that both the key and the arm give an amount, so the
arm's unit cancels and an amount placed on a compound that is not in the mixture carries no penalty; such compounds are
counted separately by score_oprd25.py.
"""
import re

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
RANK = {"certain": 3, "found": 3, "probable": 2, "likely": 2, "possible": 1, "possibly": 1}
NOT_SCORED = ["ClC(Cl)Cl", "[2H]C(Cl)(Cl)Cl", "O", "[2H]O[2H]", "CCO", "CO", "CC(=O)C", "CC#N", "CS(=O)C", "O(Cc1ccccc1)Cc1ccccc1",
              "CC(=O)O", "CC(=O)[O-]", "[NH4+]", "N", "C1CCOC1", "ClCCl", "c1ccccc1", "Cc1ccccc1", "CCCCCC", "CCOC(=O)C", "CCOCC"]


def ik14(smiles):
    """Connectivity key of the largest fragment (first block of the InChIKey), None for an unreadable structure."""
    mol = Chem.MolFromSmiles(str(smiles)) if smiles else None
    if mol is None:
        return None
    parts = Chem.GetMolFrags(mol, asMols=True)
    return Chem.MolToInchiKey(max(parts, key=lambda m: m.GetNumHeavyAtoms()))[:14]


IGNORED = {ik14(s) for s in NOT_SCORED}


def amount(value):
    """A listed amount as a number: a bare range gives its middle, anything else its first number."""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "")
    both = re.fullmatch(r"\s*(?:about\s*)?(\d+\.?\d*)\s*to\s*(\d+\.?\d*)\s*", text)
    if both:
        return (float(both.group(1)) + float(both.group(2))) / 2
    first = re.search(r"\d+\.?\d*", text)
    return float(first.group(0)) if first and not text.lower().startswith("not quantified") else None


def calls(arm, record):
    """{structure key: (rank of the word shown, amount or None)} for one run record. Structures are matched by
    constitution, so entries of one constitution (stereoisomers, a structure listed twice) are one species: the highest
    word, the amounts added. A look-alike set counts only when its members are one constitution; then it is one entry
    with the set's word and amount."""
    report = record.get("report") or {}
    items = (record.get("compounds") if arm == "no_llm" else record.get("session_compounds") or record.get("compounds") if arm == "quick"
             else report.get("compounds")) or []
    out, sets = {}, {}

    def put(key, word, value):
        rank = RANK.get(str(word or "").strip().lower(), 0)
        if key and key not in IGNORED and rank:
            old, new = out.get(key, (0, None)), amount(value)
            out[key] = (max(rank, old[0]), new if old[1] is None else old[1] + (new or 0))

    for item in items:
        if isinstance(item, dict) and str(item.get("set") or "").strip():
            sets.setdefault(str(item["set"]).strip(), []).append(item)
    for members in sets.values():      # the Full analysis and Quick records carry each set on its members
        keys = {ik14(m.get("smiles")) for m in members} - {None} - IGNORED
        if len(keys) == 1:
            first = members[0]
            put(next(iter(keys)), first.get("set_confidence") or first.get("word") or first.get("confidence"), first.get("set_amount") or first.get("amount"))
    for group in report.get("sets") or []:
        keys = {ik14(m.get("smiles")) for m in group.get("members") or [] if isinstance(m, dict)} - {None} - IGNORED
        if len(keys) == 1 and str(group.get("name") or "").strip() not in sets:
            put(next(iter(keys)), group.get("confidence"), group.get("amount"))
    for item in items:
        if isinstance(item, dict) and not str(item.get("set") or "").strip():
            put(ik14(item.get("smiles")), item.get("word") or item.get("confidence"), item.get("amount"))
    return out


def share_error(truth, listed):
    """Mean absolute error of mole shares over the species with a true amount that the arm listed with an amount
    (None for fewer than two): shares, so a factor common to the whole tube cancels."""
    common = [k for k in truth if truth[k] > 0 and (listed.get(k) or 0) > 0]
    if len(common) < 2:
        return None
    total_true, total_listed = sum(truth[k] for k in common), sum(listed[k] for k in common)
    return sum(abs(truth[k] / total_true - listed[k] / total_listed) for k in common) / len(common)


def verified(truth, found, cut=2, fold=2.0):
    """The species of the key that the arm named at a confident word (rank >= cut) AND quantified within `fold` of the
    truth. The amount is compared as a mole share over the species that both the key and the arm give an amount, so
    the arm's unit cancels; with fewer than two such species no amount can be checked and nothing is verified. One
    rule for every arm: a confident name with no amount is not verified."""
    listed = {k: v[1] for k, v in found.items()}
    common = [k for k in truth if truth[k] > 0 and (listed.get(k) or 0) > 0]
    if len(common) < 2:
        return set()
    total_true, total_listed = sum(truth[k] for k in common), sum(listed[k] for k in common)
    return {k for k in common if found[k][0] >= cut
            and 1 / fold <= (listed[k] / total_listed) / (truth[k] / total_true) <= fold}
