"""Noise and t1-ridge levels of real spectra, read with the app's readers from the raw data, to set the levels of
the generated tubes. Prints numbers only (no sample names beyond the folder's own).
   1D: tallest peak outside the solvent windows / noise sd (noise sd = the smallest robust sd among 40 windows)
   2D: tallest |peak| / thermal sd (lower quartile of the columns' robust sd along F1), and for the five tallest
       peaks in different columns: the ridge = sqrt(column sd^2 - thermal^2) as a fraction of the peak height
   python -I -B measure_real.py <label> <experiment folder> [<label> <experiment folder> ...]"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("SHIFT_HAPPENS_SRC", str(Path(__file__).resolve().parents[3] / "Shift-Happens" / "src")))
from reactionnmr.adapters.bruker_2d import read_bruker_2d  # noqa: E402
from reactionnmr.adapters.instrument_files import read_bruker_fid  # noqa: E402

SKIP = {"1H": [(7.20, 7.32), (-0.2, 0.15)], "13C": [(76.4, 77.9)]}


def robust(values, axis=None):
    middle = np.median(values, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(values - middle), axis=axis)


def one_d(got):
    data, x = np.asarray(got["data"], dtype=float), np.asarray(got["axes"][0]["values"])
    noise = min(robust(part) for part in np.array_split(data, 40))
    keep = np.ones(len(x), dtype=bool)
    for lo, hi in SKIP.get(got["kind"], []):
        keep &= ~((x > lo) & (x < hi))
    return {"tallest / noise": float(data[keep].max() / noise), "tallest at": float(x[keep][np.argmax(data[keep])])}


def two_d(got):
    data = np.asarray(got["data"], dtype=float)
    columns = robust(data, axis=0)
    thermal = float(np.percentile(columns, 25))
    height = np.abs(data).max(axis=0)
    order, picked = np.argsort(height)[::-1], []
    for column in order:
        if all(abs(column - p) > 12 for p in picked):
            picked.append(int(column))
        if len(picked) == 5:
            break
    ridge = [float(np.sqrt(max(columns[c] ** 2 - thermal ** 2, 0.0)) / height[c]) for c in picked]
    return {"tallest / noise": float(np.abs(data).max() / thermal), "ridge / peak (five tallest columns)": [round(r, 4) for r in ridge],
            "ridge / thermal": [round(float(columns[c] / thermal), 1) for c in picked], "shape": data.shape,
            "increments": got["processing"]["increments_sampled"], "reconstructed": got["processing"]["increments_reconstructed"]}


if __name__ == "__main__":
    for label, folder in zip(sys.argv[1::2], sys.argv[2::2]):
        folder = Path(folder)
        try:
            if (folder / "ser").exists():
                got = read_bruker_2d(folder, sorted((folder / "pdata").iterdir())[0])
                print(label, got["kind"], two_d(got))
            else:
                got = read_bruker_fid(folder)
                print(label, got["kind"], one_d(got))
        except Exception as error:
            print(label, "not read:", type(error).__name__, str(error)[:140])
