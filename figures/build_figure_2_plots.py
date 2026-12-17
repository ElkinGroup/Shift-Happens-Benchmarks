"""Draw the Figure 2 benchmark panels (B, C, D) from score files in results/. Every number drawn is read from a file.

    python figures/build_figure_2_plots.py [--candidates FILE] [--mixtures FILE]

--candidates  the candidate benchmark's scores.json (default: results/run_2026-12-15/oprd_imp/scores.json)
--mixtures    the simulated mixtures' oprd25_scores.json (default: results/mixtures/oprd25_scores.json)
Writes figures/out/figure2_panels_bcd.pdf.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent / "out"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, default=RESULTS / "run_2026-12-15" / "oprd_imp" / "scores.json")
    parser.add_argument("--mixtures", type=Path, default=RESULTS / "mixtures" / "oprd25_scores.json")
    args = parser.parse_args()
    candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
    recall = {row["arm"]: 100 * row["exact"] / candidates["formed_impurities"] for row in candidates["arms"]}

    oprd25 = json.loads(args.mixtures.read_text(encoding="utf-8"))
    by_arm: dict[str, list[dict]] = {}
    for row in oprd25:
        by_arm.setdefault(row["arm"], []).append(row)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), dpi=200)

    # Panel B: OPRD-Imp 62-paper candidate recall
    arms_b = [
        ("Basic rules", recall["First-round templates"], False),
        ("Expanded rules", recall["Template bank"], False),
        ("LLM only", recall["Fable 5.2 alone (scheme-only)"], False),
        ("Rules + LLM", recall["Template bank + Fable 5.2 (Shift Happens)"], True),
    ]
    ax = axes[0]
    xs = np.arange(len(arms_b))
    for i, (lbl, val, solid) in enumerate(arms_b):
        ax.bar(i, val, color=("#4F46E5" if solid else "white"), edgecolor=("#4F46E5" if solid else "#64748B"), lw=1.5)
        ax.text(i, val + 2, f"{val:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs, [a[0] for a in arms_b], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Impurity recall (%)", fontsize=9)
    ax.set_title("B. OPRD-Imp (341 impurities, 62 papers)", fontsize=9, fontweight="bold")

    # Panel C: Undrawn side products (of 63) across 25 virtual crudes
    order_c = [
        ("No-model app (Shift Happens)", "Local fit", "white", "#64748B"),
        ("Opus chat, pictures", "Opus plots", "white", "#0D9488"),
        ("Quick (Shift Happens)", "SH Quick", "#0D9488", "#0D9488"),
        ("Fable chat, code, one sentence", "Fable+Py", "white", "#4F46E5"),
        ("Fable chat, code, app's report fields", "Fable+Py, app's fields", "white", "#4F46E5"),
        ("Full analysis (Shift Happens)", "SH Full", "#4F46E5", "#4F46E5"),
    ]
    ax = axes[1]
    for i, (k, lbl, fc, ec) in enumerate(order_c):
        rows = by_arm.get(k, [])
        pct = 100.0 * sum(r["verified_side"] for r in rows) / max(1, sum(r["n_side"] for r in rows))
        ax.bar(i, pct, color=fc, edgecolor=ec, lw=1.5)
        ax.text(i, pct + 2, f"{pct:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(np.arange(len(order_c)), [c[1] for c in order_c], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Undrawn side products ID'd (%)", fontsize=9)
    ax.set_title("C. Virtual crudes (63 side products)", fontsize=9, fontweight="bold")

    # Panel D: All 114 species quantified vs mean API cost
    ax = axes[2]
    for k, lbl, fc, ec in order_c:
        rows = by_arm.get(k, [])
        if not rows:
            continue
        pct = 100.0 * sum(r["verified"] for r in rows) / max(1, sum(r["n_key"] for r in rows))
        cost = sum(r["dollars"] for r in rows) / len(rows)
        ax.scatter(max(cost, 0.05), pct, s=70, facecolor=fc, edgecolor=ec, lw=1.8, zorder=3)
        ax.annotate(f"{lbl} (${cost:.2f})", (max(cost, 0.05), pct), xytext=(5, -4), textcoords="offset points", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 15)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Mean API cost / mixture (US$, log)", fontsize=9)
    ax.set_ylabel("All 114 species quantified (%)", fontsize=9)
    ax.set_title("D. Accuracy vs. API cost", fontsize=9, fontweight="bold")

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    out_pdf = OUT_DIR / "figure2_panels_bcd.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Wrote {out_pdf} from {args.candidates} and {args.mixtures} ({len(oprd25)} mixture rows)")


if __name__ == "__main__":
    main()
