"""What one species contributes to a simulated mixture, and the acquisition settings of its five spectra. Used by
build_oprd25_tubes.py, which holds the compositions' side of the build.

  spectra   1H: exact spin simulation (sim.py). 13C: one line per carbon, carbons without H at 0.35 of the height.
            HSQC: one peak per C-H, CH2 negative. HMBC: two- and three-bond pairs at 0.15-0.6 of the height, 15 %
            absent. COSY: diagonal and coupled pairs. All written as causal time-domain data passed through an
            emulated console digital filter (rawfiles.py).
  noise     thermal noise set from the mixture's tallest solute peak: TARGET[kind] is that peak over the noise sd
            after the app's processing. TARGET and the t1 jitter (ridges) were measured on three real crudes
            (measure_real.py)."""
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).parent))
import rawfiles  # noqa: E402
import sim  # noqa: E402

H_MHZ, C_MHZ = 500.13, 125.76
ONE_D = {"1H": dict(bf=H_MHZ, carrier=6.0, sw=7000.0, points=16384, size=32768, broadening=0.3, program="zg30", scans=16, delay=10.0),
         "13C": dict(bf=C_MHZ, carrier=100.0, sw=30000.0, points=32768, size=65536, broadening=1.0, program="zgpg30", scans=256, delay=2.0)}
AXES = {"HSQC": dict(h_bf=H_MHZ, f1_bf=C_MHZ, h_centre=5.5, h_sw=13.0, f1_centre=100.0, f1_sw=210.0, points=1024, increments=128),
        "HMBC": dict(h_bf=H_MHZ, f1_bf=C_MHZ, h_centre=5.5, h_sw=13.0, f1_centre=105.0, f1_sw=230.0, points=1024, increments=128),
        "COSY": dict(h_bf=H_MHZ, f1_bf=H_MHZ, h_centre=5.5, h_sw=13.0, f1_centre=5.5, f1_sw=13.0, points=1024, increments=128)}
FOLDER = {"1H": "1", "13C": "2", "HSQC": "3", "HMBC": "4", "COSY": "5"}
TARGET = {"1H": 6000.0, "13C": 50.0, "HSQC": 500.0, "HMBC": 500.0, "COSY": 6000.0}   # tallest solute peak / noise sd, real crudes
K2D = {"HSQC": 109.99, "HMBC": 73.63, "COSY": 55.71}        # (tallest / thermal sd) x FID noise sd, amplitude 1
JITTER = {"HSQC": 0.022, "HMBC": 0.026, "COSY": 0.019}      # gives ridge / peak 0.0017, 0.0020, 0.0014, as measured
# written into each key as "setting_values"; "sides" and "band" are not read by the build (the compositions file sets them)
SETTING = dict(experiments=("1H", "13C", "HSQC", "HMBC", "COSY"), sides=4, band=(0.02, 0.15), noise=1.0)
SOLVENT_1H = [(7.26, 0.05, 0.8), (1.56, 0.20, 4.0), (0.0, 0.10, 0.7)]   # CHCl3, water, TMS: (ppm, protons' worth, width Hz)


def unit_parts(mol, h, c, rng, avoid):
    """One species at amount 1: its 1H FID, 13C lines and 2D peak lists, with the peak-to-peak variation and the
    protons on O / N (clear of the solvent lines in `avoid`) drawn once."""
    on_hetero = sim.exchangeable(mol, rng, avoid)
    lines = sim.lines_1h(mol, h, H_MHZ, float(rng.uniform(0.8, 1.3)), on_hetero)
    exchangeable = [{"atom": atom, "kind": kind, "ppm": ppm, "width_hz": width, "protons": mol.GetAtomWithIdx(atom).GetTotalNumHs()}
                    for atom, (ppm, width, kind) in on_hetero.items()]
    carbon = [(ppm, (1.0 if mol.GetAtomWithIdx(i).GetTotalNumHs() else 0.35) * float(rng.uniform(0.85, 1.15)), 1.0) for i, ppm in sorted(c.items())]
    pairs, far = sim.hc_pairs(mol, h, c)
    hsqc = [(hp, cp, n * float(rng.uniform(0.85, 1.15)) * (-1 if n == 2 else 1)) for hp, cp, n in pairs]
    protons = {i: mol.GetAtomWithIdx(i).GetTotalNumHs() for i in h}
    hmbc = []
    for i in sorted(h):
        for j in sorted(c):
            if j != i and Chem.GetDistanceMatrix(mol)[i][j] in (1, 2) and rng.uniform() > 0.15:
                hmbc.append((h[i], c[j], protons[i] * float(rng.uniform(0.15, 0.6))))
    cosy = [(h[i], h[i], float(protons[i])) for i in sorted(h)]
    for (a, b), j in sorted(sim.couplings(mol).items()):
        if a in h and b in h and abs(h[a] - h[b]) > 0.02:
            factor = float(rng.uniform(0.25, 0.6) if j >= 5 else rng.uniform(0.05, 0.15)) * (protons[a] * protons[b]) ** 0.5
            cosy += [(h[a], h[b], factor), (h[b], h[a], factor)]
    return {"1H": fine_fid(lines, "1H"), "13C": carbon, "HSQC": hsqc, "HMBC": hmbc, "COSY": cosy, "xh": exchangeable}


def fine_fid(lines, kind):
    """The lines' signal at rawfiles.OVER times the stored sampling rate, time zero first (rawfiles.filtered stores it)."""
    one = ONE_D[kind]
    return sim.fid(lines, one["bf"], one["carrier"], one["sw"] * rawfiles.OVER, one["points"] * rawfiles.OVER)


def noise_1d(stored, kind, target):
    """Noise sd per stored point that puts the tallest peak of this (solute-only) stored signal at `target` x the noise
    sd after the app's window."""
    one = ONE_D[kind]
    fid = np.roll(stored, -rawfiles.GRPDLY)
    window = np.exp(-np.pi * one["broadening"] * np.arange(len(fid)) / one["sw"])
    top = float(np.fft.fft(fid * window, one["size"]).real.max())
    return top / (target * float(np.sqrt((window ** 2).sum())))
