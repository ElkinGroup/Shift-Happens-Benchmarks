"""Spectrum of one compound from its structure and assigned shifts, for species with no measured raw spectrum.

1H: the protons are grouped into coupled fragments (couplings from the bonding pattern, see `couplings`), and each
fragment of up to MAX_SPINS spins is solved exactly (spin Hamiltonian, Zeeman basis), so equivalent protons do not
split each other, strongly coupled multiplets lean toward each other, and the transition intensities of a fragment
add up to its number of protons. Larger fragments fall back to first-order splitting. Protons on O / N are broad
singlets (tens of Hz; S-H a few Hz) whose shift and width are drawn from the range of their kind (XH, `exchangeable`), clear of the
lines of the solvents the scheme lists (`solvent_lines`). Every line becomes a decaying complex exponential in the FID (`fid`), so areas equal moles x protons.

    lines_1h(mol, shifts, field_mhz)       -> [(ppm, intensity in protons, width Hz)]
    exchangeable(mol, rng, avoid)          -> {O or N atom: (ppm, width Hz, kind)}
    fid(lines, field_mhz, carrier_ppm, width_hz, points) -> complex FID (time zero first, no group delay)
    hc_pairs(mol, h_shift, c_shift)        -> one-bond (1H, 13C, protons) and two/three-bond (1H, 13C) pairs
`shifts` maps the index of a heavy atom (in the molecule without explicit H) to the shift of the protons on it.
   python -I sim.py <out.png>      draws six test compounds"""
import itertools
import sys

import numpy as np
from rdkit import Chem

MAX_SPINS = 9
# Protons on O / N / S in CDCl3: kind -> ((ppm low, ppm high), (width low, width high in Hz)). The shift of such a proton
# moves with concentration, water and temperature, so each one is drawn from the range of its kind (`exchangeable`).
XH = {"acid": ((10.5, 12.5), (40.0, 90.0)),                 # carboxylic and sulfonic acids
      "phenol": ((4.6, 6.5), (15.0, 40.0)),
      "phenol, hydrogen-bonded": ((10.5, 12.5), (15.0, 30.0)),   # ortho to C=O or NO2
      "alcohol": ((1.6, 3.2), (15.0, 40.0)),
      "N-hydroxy": ((7.0, 9.5), (20.0, 50.0)),               # oxime, hydroxylamine, N-hydroxy heterocycle
      "alkylamine": ((1.0, 2.4), (20.0, 50.0)),
      "arylamine NH2": ((3.4, 4.4), (20.0, 50.0)),           # on a carbocyclic ring
      "heteroarylamine NH2": ((4.4, 5.6), (20.0, 50.0)),     # on a ring that holds N, O or S
      "N-alkyl arylamine": ((3.5, 4.9), (20.0, 50.0)),
      "diarylamine": ((5.6, 7.6), (15.0, 40.0)),
      "hydrazine": ((3.0, 4.5), (20.0, 50.0)),
      "primary amide": ((5.4, 6.6), (20.0, 50.0)),
      "alkyl amide": ((5.6, 6.9), (15.0, 35.0)),             # C(=O)NH-alkyl
      "anilide": ((7.2, 8.6), (15.0, 35.0)),                 # C(=O)NH-aryl
      "carbamate or urea, N-alkyl": ((4.5, 5.3), (15.0, 35.0)),
      "carbamate or urea, N-aryl": ((6.3, 7.0), (15.0, 35.0)),
      "hydrazide": ((6.3, 7.5), (15.0, 35.0)),
      "imide": ((7.8, 9.0), (20.0, 50.0)),
      "sulfonamide, N-alkyl or NH2": ((4.5, 5.5), (15.0, 40.0)),
      "sulfonamide, N-aryl": ((6.5, 7.5), (15.0, 40.0)),
      "pyrrole or indole NH": ((8.0, 8.6), (20.0, 50.0)),
      "azole NH": ((9.5, 12.5), (30.0, 80.0)),               # pyrazole, imidazole, triazole and their benzo forms
      "pyridone or lactam NH in a ring": ((10.5, 13.0), (30.0, 80.0)),
      "arenethiol": ((3.3, 3.9), (3.0, 10.0)), "alkanethiol": ((1.2, 1.7), (3.0, 10.0))}   # S-H: slow exchange, a narrower line
# 1H lines in CDCl3 of solvents a scheme may list (Fulmer et al., Organometallics 2010, 29, 2176; canonical SMILES)
SOLVENT_LINES = {"CC(C)=O": (2.17,), "CC#N": (2.10,), "c1ccccc1": (7.36,), "CC(C)(C)O": (1.28,), "ClC(Cl)Cl": (7.26,), "C1CCCCC1": (1.43,),
                 "ClCCCl": (3.73,), "ClCCl": (5.30,), "CCOCC": (1.21, 3.48), "CN(C)C=O": (8.02, 2.96, 2.88), "CC(=O)N(C)C": (3.02, 2.94, 2.09),
                 "CS(C)=O": (2.62,), "C1COCCO1": (3.71,), "CCO": (1.25, 3.72), "CCOC(C)=O": (1.26, 2.05, 4.12), "CCCCC": (0.88, 1.27),
                 "CCCCCC": (0.88, 1.26), "CCCCCCC": (0.88, 1.26), "CO": (3.49,), "CC(C)O": (1.22, 4.04), "c1ccncc1": (7.29, 7.68, 8.62),
                 "C1CCOC1": (1.85, 3.76), "Cc1ccccc1": (2.36, 7.17, 7.25), "CCN(CC)CC": (1.03, 2.53), "CCN(C(C)C)C(C)C": (1.02, 2.47, 3.02),
                 "CC(=O)O": (2.10,), "O": (1.56,), "COCCOC": (3.40, 3.55), "COCCO": (3.40, 3.54, 3.72), "COC(C)(C)C": (1.19, 3.22),
                 "CN1CCCC1=O": (2.03, 2.38, 2.85, 3.39), "CCCCO": (0.94, 1.39, 1.56, 3.65), "O=CO": (8.03,), "C[N+](=O)[O-]": (4.33,),
                 "Clc1ccccc1": (7.14, 7.24, 7.30, 7.34), "Cc1ccccc1C": (2.26, 7.11), "OCCO": (3.76,), "CC(C)OC(C)C": (1.12, 3.64),
                 "CCC(C)=O": (1.06, 2.14, 2.46), "CC1CCCO1": (1.23, 1.41, 1.88, 3.71, 3.90, 3.94)}


def kind_of_xh(atom):
    """Which kind of exchangeable proton (a key of XH) sits on this O, N or S."""
    mol = atom.GetOwningMol()
    if atom.GetAtomicNum() == 16:
        return "arenethiol" if any(n.GetIsAromatic() for n in atom.GetNeighbors()) else "alkanethiol"

    def double_to(centre, elements):
        return any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(centre).GetAtomicNum() in elements for b in centre.GetBonds())
    near = list(atom.GetNeighbors())
    carbonyls = [n for n in near if n.GetAtomicNum() == 6 and not n.GetIsAromatic() and double_to(n, (8, 16))]
    sulfonyl = any(n.GetAtomicNum() in (15, 16) and double_to(n, (8,)) for n in near)
    aryl = [n for n in near if n.GetAtomicNum() == 6 and n.GetIsAromatic()]
    if atom.GetAtomicNum() == 8:
        if carbonyls or sulfonyl:
            return "acid"
        if any(n.GetAtomicNum() == 7 for n in near):
            return "N-hydroxy"
        if not aryl:
            return "alcohol"
        bonded = any((o.GetAtomicNum() == 6 and double_to(o, (8,))) or (o.GetAtomicNum() == 7 and double_to(o, (8,)))
                     for ortho in aryl[0].GetNeighbors() if ortho.GetIsAromatic() for o in ortho.GetNeighbors() if not o.GetIsAromatic())
        return "phenol, hydrogen-bonded" if bonded else "phenol"
    if atom.GetIsAromatic():
        if any(n.GetAtomicNum() == 6 and double_to(n, (8, 16)) for n in near):
            return "pyridone or lactam NH in a ring"
        ring = next((r for r in mol.GetRingInfo().AtomRings() if atom.GetIdx() in r and len(r) == 5), ())
        return "azole NH" if sum(mol.GetAtomWithIdx(i).GetAtomicNum() == 7 for i in ring) > 1 else "pyrrole or indole NH"
    if len(carbonyls) >= 2:
        return "imide"
    on_nitrogen = any(n.GetAtomicNum() == 7 for n in near)
    if carbonyls:
        if on_nitrogen:
            return "hydrazide"
        if any(o.GetAtomicNum() in (7, 8) and o.GetIdx() != atom.GetIdx() and mol.GetBondBetweenAtoms(carbonyls[0].GetIdx(), o.GetIdx()).GetBondTypeAsDouble() == 1
               for o in carbonyls[0].GetNeighbors()):
            return "carbamate or urea, N-aryl" if aryl else "carbamate or urea, N-alkyl"
        return "primary amide" if atom.GetTotalNumHs() == 2 else "anilide" if aryl else "alkyl amide"
    if sulfonyl:
        return "sulfonamide, N-aryl" if aryl else "sulfonamide, N-alkyl or NH2"
    if on_nitrogen:
        return "hydrazine"
    if not aryl:
        return "alkylamine"
    if len(aryl) == 2:
        return "diarylamine"
    if atom.GetTotalNumHs() == 1:
        return "N-alkyl arylamine"
    hetero_ring = any(aryl[0].GetIdx() in r and any(mol.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in r) for r in mol.GetRingInfo().AtomRings())
    return "heteroarylamine NH2" if hetero_ring else "arylamine NH2"


def solvent_lines(listed):
    """1H shifts (ppm, CDCl3) of the common solvents among the listed SMILES, with CHCl3, water and TMS, which every tube has."""
    found = {7.26, 1.56, 0.0}
    for text in listed:
        mol = Chem.MolFromSmiles(text or "")
        found.update(SOLVENT_LINES.get(Chem.MolToSmiles(mol) if mol is not None else "", ()))
    return sorted(found)


def exchangeable(mol, rng, avoid=(), clear=0.05):
    """{O, N or S atom: (ppm, width Hz, kind)} for every proton on O, N or S: shift and width drawn evenly from the range of
    its kind (XH), the shift drawn again while it is within `clear` ppm of a line in `avoid`."""
    out = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in (7, 8, 16) and atom.GetTotalNumHs() > 0:
            kind = kind_of_xh(atom)
            (low, high), widths = XH[kind]
            for _ in range(1000):
                ppm = round(float(rng.uniform(low, high)), 3)
                if all(abs(ppm - line) >= clear for line in avoid):
                    break
            else:
                raise ValueError(f"no place for a {kind} proton between {low} and {high} ppm clear of {avoid}")
            out[atom.GetIdx()] = (ppm, round(float(rng.uniform(*widths)), 1), kind)
    return out


def couplings(mol):
    """{(heavy atom a, heavy atom b): J in Hz} between the protons on a and those on b (a < b), from the bonding pattern."""
    table = {}
    carbon_h = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6 and a.GetTotalNumHs() > 0]
    ring = mol.GetRingInfo()
    for a, b in itertools.combinations(carbon_h, 2):
        first, second = mol.GetAtomWithIdx(a), mol.GetAtomWithIdx(b)
        bond = mol.GetBondBetweenAtoms(a, b)
        if bond is not None:   # three-bond H-C-C-H
            if bond.GetIsAromatic():
                size = min((len(r) for r in ring.AtomRings() if a in r and b in r), default=6)
                hetero = any(n.GetAtomicNum() != 6 and n.GetIsAromatic() for atom in (first, second) for n in atom.GetNeighbors())
                value = 3.4 if size == 5 else 5.0 if hetero else 7.8
            elif bond.GetBondTypeAsDouble() == 2:
                stereo = bond.GetStereo()
                in_ring = bond.IsInRing()
                value = 10.5 if in_ring or stereo == Chem.BondStereo.STEREOZ else 16.0 if stereo == Chem.BondStereo.STEREOE else \
                    (17.0 if first.GetTotalNumHs() == 2 or second.GetTotalNumHs() == 2 else 15.5)
            else:
                kinds = {first.GetHybridization(), second.GetHybridization()}
                aldehyde = any(x.GetTotalNumHs() == 1 and any(bd.GetBondTypeAsDouble() == 2 and bd.GetOtherAtom(x).GetAtomicNum() == 8
                                                               for bd in x.GetBonds()) for x in (first, second))
                value = 2.0 if aldehyde else 7.0 if kinds == {Chem.HybridizationType.SP3} else 6.5
            table[(a, b)] = value
        elif first.GetIsAromatic() and second.GetIsAromatic():   # four-bond, meta in one aromatic ring
            shared = [n for n in first.GetNeighbors() if mol.GetBondBetweenAtoms(n.GetIdx(), b) is not None and n.GetIsAromatic()]
            if shared and any(a in r and b in r for r in ring.AtomRings()):
                table[(a, b)] = 1.6
    for atom in mol.GetAtoms():   # the two protons of a terminal =CH2 split each other only if given different shifts
        pass
    return table


def solve(freqs, j):
    """Exact transitions of a coupled fragment: freqs in Hz (one per spin), j a symmetric matrix in Hz -> (Hz, intensity)."""
    n = len(freqs)
    dim = 2 ** n
    bits = (np.arange(dim)[:, None] >> np.arange(n)[None, :]) & 1          # 1 = spin down
    mz = 0.5 - bits
    energy = mz @ np.asarray(freqs)
    for a in range(n):
        for b in range(a + 1, n):
            energy = energy + j[a][b] * mz[:, a] * mz[:, b]
    h = np.diag(energy)
    states = np.arange(dim)
    for a in range(n):
        for b in range(a + 1, n):
            if not j[a][b]:
                continue
            flip = states[(bits[:, a] != bits[:, b])]
            partner = flip ^ (1 << a) ^ (1 << b)
            h[flip, partner] += 0.5 * j[a][b]
    values, vectors = np.linalg.eigh(h)
    ix = np.zeros((dim, dim))
    for a in range(n):
        ix[states, states ^ (1 << a)] += 0.5
    moment = vectors.T @ ix @ vectors
    strength = moment ** 2
    gap = values[None, :] - values[:, None]
    keep = (gap > 0) & (strength > 1e-6)
    out_f, out_i = gap[keep], strength[keep]
    return out_f, out_i * (n / out_i.sum())


def first_order(freq, protons, partners):
    """First-order multiplet: partners = [(J, number of protons)] -> (Hz, intensity)."""
    lines = {0.0: 1.0}
    for value, count in partners:
        for _ in range(count):
            new = {}
            for offset, weight in lines.items():
                for sign in (-0.5, 0.5):
                    key = round(offset + sign * value, 4)
                    new[key] = new.get(key, 0.0) + weight / 2
            lines = new
    return np.array([freq + o for o in lines]), np.array([protons * w for w in lines.values()])


def lines_1h(mol, shifts, field_mhz, width_hz=0.9, exchangeable=None):
    """[(ppm, protons, width Hz)] for every 1H line of the compound. `exchangeable`: {O or N atom: (ppm, width Hz)} as from
    `exchangeable`; a proton it leaves out sits at the middle of the range of its kind."""
    groups = {i: mol.GetAtomWithIdx(i).GetTotalNumHs() for i in shifts if mol.GetAtomWithIdx(i).GetTotalNumHs() > 0}
    table = {pair: value for pair, value in couplings(mol).items() if pair[0] in groups and pair[1] in groups}
    parent = {i: i for i in groups}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for a, b in table:
        parent[root(a)] = root(b)
    fragments = {}
    for i in groups:
        fragments.setdefault(root(i), []).append(i)
    lines = []
    for members in fragments.values():
        total = sum(groups[i] for i in members)
        if 1 < len(members) and total <= MAX_SPINS:
            owner = [i for i in members for _ in range(groups[i])]
            freqs = [shifts[i] * field_mhz for i in owner]
            j = [[0.0 if x == y else table.get((min(x, y), max(x, y)), 0.0) for y in owner] for x in owner]
            f, s = solve(freqs, j)
            lines += [(fi / field_mhz, si, width_hz) for fi, si in zip(f, s)]
        else:
            for i in members:
                partners = [(v, groups[b if a == i else a]) for (a, b), v in table.items() if i in (a, b)]
                f, s = first_order(shifts[i] * field_mhz, groups[i], partners if len(members) > 1 else [])
                lines += [(fi / field_mhz, si, width_hz) for fi, si in zip(f, s)]
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() in (7, 8, 16) and atom.GetTotalNumHs() > 0:
            (low, high), widths = XH[kind_of_xh(atom)]
            ppm, width = (exchangeable or {}).get(atom.GetIdx(), ((low + high) / 2, sum(widths) / 2))[:2]
            lines.append((ppm, float(atom.GetTotalNumHs()), width))
    return lines


def fid(lines, field_mhz, carrier_ppm, width_hz, points):
    """Complex FID of a list of (ppm, intensity, width Hz) lines: time zero first, dwell 1 / width_hz."""
    t = np.arange(points) / width_hz
    out = np.zeros(points, dtype=complex)
    merged = {}
    for ppm, strength, width in lines:   # lines closer than 0.01 Hz are one line
        key = (round((ppm - carrier_ppm) * field_mhz, 2), width)
        merged[key] = merged.get(key, 0.0) + strength
    for (offset, width), strength in merged.items():
        if strength > 1e-5:
            out += strength * np.exp((2j * np.pi * offset - np.pi * width) * t)
    return out


def hc_pairs(mol, h_shift, c_shift):
    """One-bond pairs [(1H ppm, 13C ppm, protons)] and two/three-bond pairs [(1H ppm, 13C ppm)] for HSQC and HMBC."""
    one = [(h_shift[i], c_shift[i], mol.GetAtomWithIdx(i).GetTotalNumHs()) for i in h_shift
           if i in c_shift and mol.GetAtomWithIdx(i).GetTotalNumHs() > 0]
    far = []
    paths = Chem.GetDistanceMatrix(mol)
    for i in h_shift:
        if mol.GetAtomWithIdx(i).GetTotalNumHs() == 0:
            continue
        for c in c_shift:
            if c != i and paths[i][c] in (1, 2):   # the proton is one more bond away: two- and three-bond H-C pairs
                far.append((h_shift[i], c_shift[c]))
    return one, far


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tests = [("ethyl benzoate", "CCOC(=O)c1ccccc1", {0: 1.40, 1: 4.38, 6: 8.05, 10: 8.05, 7: 7.44, 9: 7.44, 8: 7.55}),
             ("mesitylene", "Cc1cc(C)cc(C)c1", {0: 2.28, 4: 2.28, 7: 2.28, 2: 6.80, 5: 6.80, 8: 6.80}),
             ("4-bromoanisole", "COc1ccc(Br)cc1", {0: 3.78, 3: 6.78, 8: 6.78, 4: 7.37, 7: 7.37}),
             ("isopropanol", "CC(C)O", {0: 1.20, 2: 1.20, 1: 4.02}),
             ("trans-cinnamaldehyde", "O=C/C=C/c1ccccc1", {1: 9.70, 2: 6.72, 3: 7.48, 5: 7.56, 9: 7.56, 6: 7.44, 8: 7.44, 7: 7.44}),
             ("1-butanol", "CCCCO", {0: 0.94, 1: 1.39, 2: 1.56, 3: 3.65})]
    fig, axes = plt.subplots(len(tests), 1, figsize=(12, 2.2 * len(tests)))
    for ax, (name, smiles, shifts) in zip(axes, tests):
        mol = Chem.MolFromSmiles(smiles)
        lines = lines_1h(mol, shifts, 500.0)
        signal = fid(lines, 500.0, 6.0, 7000.0, 32768)
        signal[0] *= 0.5
        spectrum = np.fft.fftshift(np.fft.fft(signal * np.exp(-np.pi * 0.3 * np.arange(32768) / 7000.0), 65536)).real
        ppm = 6.0 + np.fft.fftshift(np.fft.fftfreq(65536, 1 / 7000.0)) / 500.0
        total = sum(mol.GetAtomWithIdx(i).GetTotalNumHs() for i in range(mol.GetNumAtoms()))
        areas = {f"{lo}-{hi}": round(float(spectrum[(ppm > lo) & (ppm < hi)].sum() / spectrum[(ppm > -1) & (ppm < 13)].sum() * total), 2)
                 for lo, hi in ((6.3, 8.6), (9.0, 10.5), (3.3, 4.8), (0.5, 3.0))}
        print(name, "| lines", len(lines), "| protons", total, "| protons by area per region", areas)
        ax.plot(ppm, spectrum / spectrum.max(), "k", lw=0.6)
        centre = sorted(shifts.values())
        ax.set_xlim(10.2, 0.5)
        ax.set_yticks([])
        ax.text(0.01, 0.8, name, transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(sys.argv[1], dpi=100)
