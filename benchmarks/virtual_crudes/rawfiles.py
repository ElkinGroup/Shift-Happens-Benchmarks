"""Raw Bruker experiment folders written from time-domain signals (fid / ser, acqus, acqu2s, procs, proc2s; no
processed data). Every FID is causal: a sum of decaying complex exponentials that starts at time zero, passed through
a digital filter with the console's group delay (`filtered`), as an instrument stores it.

    write_1d(folder, fid, ...)                 1H or 13C
    write_2d(folder, kind, peaks, ...)         "HSQC" (echo-antiecho, phase sensitive, CH2 negative),
                                               "HMBC" and "COSY" (QF, magnitude)
  peaks: [(F2 ppm, F1 ppm, amplitude)]. t1 noise: every increment's FID is multiplied by (1 + e) exp(i p), e and p
  normal with the given standard deviations, which leaves a ridge along F1 under each peak in proportion to its height.

The sign of the F1 rotation and the receiver phase were fixed with the app's own readers as the reference
(check_rawfiles.py), and those readers were validated against TopSpin on instrument data."""
from pathlib import Path

import numpy as np

GRPDLY = 68
OVER = 4      # signals are made at OVER times the stored sampling rate, then filtered as the console does
KINDS = {  # pulse program, F1 nucleus, FnMODE, procs PH_mod, proc2s PH_mod, window (WDW, SSB) in both dimensions
    "HSQC": ("hsqcedetgpsp.3", "13C", 6, 1, 1, (4, 2)),
    "HMBC": ("hmbcgplpndqf", "13C", 1, 0, 2, (3, 0)),
    "COSY": ("cosygpppqf", "1H", 1, 0, 2, (3, 0)),
}
F1_SIGN = {"HSQC": -1.0, "HMBC": -1.0, "COSY": -1.0}


def _ints(rows):
    rows = np.atleast_2d(rows)
    scale = 1e7 / max(float(np.max(np.abs(rows))), 1e-12)
    out = np.empty((rows.shape[0], 2 * rows.shape[1]), dtype="<i4")
    out[:, 0::2] = np.rint(rows.real * scale)
    out[:, 1::2] = np.rint(rows.imag * scale)
    return out.tobytes()


def filtered(fine, full_first=False):
    """What a console's digital filter stores for signals sampled OVER times faster than the stored rate (time zero
    first; one signal per row): a symmetric low-pass to 0.95 of the stored spectral width, then every OVER-th point.
    The filter's delay is GRPDLY stored points, so the signal rises smoothly before time zero instead of starting at
    full height, as on an instrument; a reader that leaves the delay in and one that removes it both get clean lines.
    The filter leaves the point at time zero at half height. `full_first` restores it to full height, which the app's
    1D reader assumes (it halves that point once the delay is removed; at half height the halving leaves a negative
    baseline of several noise sd). A real 1H FID has that point at 0.63 of the next one."""
    from scipy.signal import fftconvolve, firwin
    fine = np.atleast_2d(fine).astype(complex)
    fine[:, 0] *= 0.5   # a signal that begins at time zero is half there at its first instant
    taps = firwin(2 * GRPDLY * OVER + 1, 0.95 / OVER)
    stored = fftconvolve(fine, taps[None, :], mode="full", axes=1)[:, ::OVER][:, :fine.shape[1] // OVER]
    if full_first:
        stored[:, GRPDLY] += fine[:, 0]
    return stored


def _acqus(nucleus, pulse_program, points, sw_ppm, bf, sfo, scans, delay, two_d):
    return ("##TITLE= Parameter file, TopSpin 3.6.2\n##JCAMPDX= 5.0\n##$BYTORDA= 0\n##$DTYPA= 0\n##$AQ_mod= 3\n"
            f"##$PARMODE= {1 if two_d else 0}\n##$TD= {2 * points}\n##$SW= {sw_ppm:.6f}\n##$SW_h= {sw_ppm * sfo:.6f}\n"
            f"##$BF1= {bf:.7f}\n##$SFO1= {sfo:.7f}\n##$O1= {(sfo - bf) * 1e6:.4f}\n##$NUC1= <{nucleus}>\n"
            f"##$PULPROG= <{pulse_program}>\n##$SOLVENT= <CDCl3>\n##$NS= {scans}\n##$D= (0..1)\n0 {delay}\n##$P= (0..1)\n0 10.0\n"
            f"##$DECIM= 2000\n##$DSPFVS= 20\n##$GRPDLY= {float(GRPDLY):.6f}\n##$FnTYPE= 0\n##END=\n")


def write_1d(folder, fid, *, nucleus, bf, carrier_ppm, sw_hz, size, pulse_program, scans, delay, phase_deg, decoupled=False):
    """fid: complex stored signal (filtered(...)[0] plus noise), dwell 1 / sw_hz; a line at ppm was made rotating as
    exp(+2 pi i (ppm - carrier_ppm) bf t)."""
    folder = Path(folder)
    (folder / "pdata" / "1").mkdir(parents=True, exist_ok=True)
    (folder / "fid").write_bytes(_ints(np.asarray(fid) * np.exp(1j * np.deg2rad(phase_deg))))
    sfo = bf * (1 + carrier_ppm * 1e-6)
    (folder / "acqus").write_text(_acqus(nucleus, pulse_program, len(fid), sw_hz / sfo, bf, sfo, scans, delay, False), encoding="utf-8")
    (folder / "pdata" / "1" / "procs").write_text(f"##TITLE= Parameter file, TopSpin 3.6.2\n##JCAMPDX= 5.0\n##$SI= {size}\n"
                                                  f"##$SF= {bf:.7f}\n##END=\n", encoding="utf-8")
    if decoupled:
        (folder / "pulseprogram").write_text(f";{pulse_program}\n10u pl12:f2\n10u cpd2:f2\n", encoding="utf-8")


def write_2d(folder, kind, peaks, rng, *, h_bf, f1_bf, h_centre, h_sw, f1_centre, f1_sw, points=1024, increments=256, size=(1024, 1024),
             h_width=9.0, f1_width=12.0, noise=0.0, t1_amplitude=0.0, t1_phase_deg=0.0, phase_deg=0.0, scans=4, delay=1.5):
    """peaks: [(F2 ppm, F1 ppm, amplitude)]; widths in Hz; `noise` is the standard deviation of each stored point,
    in units where a peak of amplitude 1 starts its FID at 1. `increments` is the number of t1 values."""
    program, f1_nucleus, mode, ph2, ph1, window = KINDS[kind]
    h_sfo, f1_sfo = h_bf * (1 + h_centre * 1e-6), f1_bf * (1 + f1_centre * 1e-6)
    t2 = np.arange(points * OVER) / (h_sw * h_sfo * OVER)
    t1 = np.arange(increments) / (f1_sw * f1_sfo)
    peaks = np.asarray(peaks, dtype=float).reshape(-1, 3)
    direct = np.exp((2j * np.pi * (peaks[:, 0] - h_centre) * h_bf)[:, None] * t2[None, :] - np.pi * h_width * t2[None, :])
    turn = (2j * np.pi * F1_SIGN[kind] * (peaks[:, 1] - f1_centre) * f1_bf)[:, None] * t1[None, :]
    decay = np.exp(-np.pi * f1_width * t1)[None, :]
    if mode == 6:   # echo and antiecho rows alternate
        rows = np.empty((2 * increments, points * OVER), dtype=complex)
        rows[0::2] = ((-1j * peaks[:, 2])[:, None] * np.exp(turn) * decay).T @ direct
        rows[1::2] = ((-1j * peaks[:, 2])[:, None] * np.exp(-turn) * decay).T @ direct
    else:
        rows = (peaks[:, 2][:, None] * np.exp(turn) * decay).T @ direct
    if t1_amplitude or t1_phase_deg:
        rows = rows * ((1 + rng.normal(0, t1_amplitude, len(rows))) * np.exp(1j * np.deg2rad(rng.normal(0, t1_phase_deg, len(rows)))))[:, None]
    rows = filtered(rows) * np.exp(1j * np.deg2rad(phase_deg))
    if noise:
        rows = rows + rng.normal(0, noise, rows.shape) + 1j * rng.normal(0, noise, rows.shape)
    folder = Path(folder)
    (folder / "pdata" / "1").mkdir(parents=True, exist_ok=True)
    (folder / "ser").write_bytes(_ints(rows))
    (folder / "acqus").write_text(_acqus("1H", program, points, h_sw, h_bf, h_sfo, scans, delay, True), encoding="utf-8")
    (folder / "acqu2s").write_text("##TITLE= Parameter file, TopSpin 3.6.2\n##JCAMPDX= 5.0\n"
                                   f"##$TD= {len(rows)}\n##$SW= {f1_sw:.6f}\n##$SW_h= {f1_sw * f1_sfo:.6f}\n##$BF1= {f1_bf:.7f}\n"
                                   f"##$SFO1= {f1_sfo:.7f}\n##$NUC1= <{f1_nucleus}>\n##$FnMODE= {mode}\n##END=\n", encoding="utf-8")
    for name, count, bf, mode_of_phase in (("procs", size[0], h_bf, ph2), ("proc2s", size[1], f1_bf, ph1)):
        (folder / "pdata" / "1" / name).write_text(
            f"##TITLE= Parameter file, TopSpin 3.6.2\n##JCAMPDX= 5.0\n##$SI= {count}\n##$SF= {bf:.7f}\n##$WDW= {window[0]}\n"
            f"##$SSB= {window[1]}\n##$PH_mod= {mode_of_phase}\n##$PHC0= {phase_deg if name == 'procs' and mode_of_phase == 1 else 0.0:.4f}\n"
            "##$PHC1= 0.0\n##END=\n", encoding="utf-8")
