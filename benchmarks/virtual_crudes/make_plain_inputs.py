"""Inputs for the arm without code: pictures of a simulated mixture's spectra as a generic NMR program draws them,
from the spectra as the app imports them. Each enlarged 1H picture is scaled to its own window, so a reaction solvent
in large excess does not hide the rest.
   python make_plain_inputs.py <mixture> ...   -> work/plain/<mixture>/ (needs work/runs/<mixture>/no-model.rnmr)"""
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

paths.use_app()
import app_arms  # noqa: E402
from reactionnmr.store import Store  # noqa: E402

WINDOWS = [(0.5, 3.2), (3.2, 5.6), (5.6, 8.6), (8.6, 12.5)]


def mad(values):
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def one_d(x, y, kind, data, n):
    order = np.argsort(x)
    x, y = x[order], y[order].astype(float)
    y = y - np.median(y)
    spans = [(float(x.min()), float(x.max()), 1)]
    if kind.upper() == "1H":
        spans += [(lo, hi, z) for lo, hi in WINDOWS for z in (1, 25)]
    for lo, hi, zoom in spans:
        keep = (x >= lo) & (x <= hi)
        if keep.sum() < 10:
            continue
        top = float(y[keep].max()) or 1.0
        fig, ax = plt.subplots(figsize=(14, 5), dpi=110)
        ax.plot(x[keep], y[keep], lw=0.7, color="black")
        ax.set_xlim(hi, lo)
        ax.set_ylim(-0.03 * top / zoom, top / zoom)
        ax.set_xlabel(f"{kind} shift (ppm)")
        ax.set_title(f"Spectrum {n} ({kind}): {lo:.1f} to {hi:.1f} ppm, vertical scale x{zoom} of this window's tallest signal")
        ax.minorticks_on()
        ax.grid(True, which="both", lw=0.3, alpha=0.5)
        fig.tight_layout()
        fig.savefig(data / f"plot_s{n}_{kind}_{lo:.1f}_to_{hi:.1f}_x{zoom}.png")
        plt.close(fig)


def two_d(arr, ax0, ax1, kind, isotopes, data, n):
    arr = np.asarray(arr, dtype=float)
    floor = mad(arr.ravel()) or 1.0
    # noise is taken per position on the first axis: the noise of a tall signal runs along the indirect axis (t1 noise)
    center = np.median(arr, axis=1, keepdims=True)
    sigma = np.maximum(1.4826 * np.median(np.abs(arr - center), axis=1, keepdims=True), floor)
    levels = [8 * float(np.median(sigma)) * 2 ** k for k in range(9)]
    fig, ax = plt.subplots(figsize=(11, 8), dpi=110)
    ax.contour(ax0, ax1, arr.T, levels=levels, colors="tab:red", linewidths=0.5)
    ax.contour(ax0, ax1, -arr.T, levels=levels, colors="tab:blue", linewidths=0.5)
    ax.set_xlim(max(ax0), min(ax0))
    ax.set_ylim(max(ax1), min(ax1))
    ax.set_xlabel(f"{isotopes[0]} shift (ppm)")
    ax.set_ylabel(f"{isotopes[1]} shift (ppm)")
    ax.set_title(f"Spectrum {n} ({kind}): red positive, blue negative; lowest contour 8x noise, each level x2")
    ax.grid(True, lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(data / f"plot_s{n}_{kind}.png")
    plt.close(fig)


for vial in sys.argv[1:]:
    data = paths.PLAIN / vial
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    shutil.copy(paths.BUNDLES / vial / "scheme.txt", data / "scheme.txt")
    with Store(paths.RUNS / vial / "no-model.rnmr") as store:
        for n, exp, _tube, _role in app_arms._iter_unique_experiments(store):
            kind = str(exp.get("kind") or exp.get("experiment_type") or "NMR")
            arr = store.read_array(exp["data_hash"])
            axes = [np.asarray(store.read_array(a["values_hash"]), dtype=float) for a in exp["axes"]]
            if arr.ndim == 1:
                one_d(axes[0], np.asarray(arr), kind, data, n)
            else:
                # the store keeps a map as [second axis, first axis] (rows = indirect dimension)
                two_d(np.asarray(arr).T, axes[0], axes[1], kind, [a.get("isotope") or "" for a in exp["axes"]], data, n)
    print(vial, "pictures", len(list(data.glob("*.png"))))
