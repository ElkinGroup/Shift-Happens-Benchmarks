"""Score the arms on the 25 simulated mixtures from saved run records. No model call; needs only this repository.

    python score_oprd25.py --records results/mixtures/records --rows results/mixtures/oprd25_scores.json --out work/scores

--records  a folder with <mixture>/<arm>.json (default: work/runs, where run_arm.py writes)
--rows     a score file of this script; its rows are carried over for every arm that has no record under --records
           (the records of the two Opus 5.5 arms were not kept)
--out      where oprd25_scores.json and oprd25_score.txt are written (default: work/scores; never inside results/)

The answer keys are keys/<mixture>.key.json beside this file; keys/<mixture>.scheme.txt is the scheme every arm was
given. A run that was cut at its dollar stop, or whose reply holds no answer, scores zero for its mixture.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import paths  # noqa: E402
import scoring as rs  # noqa: E402

ARMS = [
    ("No-model app (Shift Happens)", "no_llm", "no-model.json"),
    ("Opus chat, pictures", "chat", "chat_opus_pic.json"),
    ("Quick (Shift Happens)", "quick", "quick.json"),
    ("Fable chat, code, one sentence", "chat", "chat_fable.json"),
    ("Fable chat, code, app's report fields", "chat", "chat_fable_fields.json"),
    ("Full analysis (Shift Happens)", "full_analysis", "full_analysis.json"),
]
TIERS = ("ticked checklist", "wider checklist", "pool (1,000 cap)", "out of pool")
ALWAYS = {rs.ik14(s) for s in ("O", "ClC(Cl)Cl", "C[Si](C)(C)C")}


def key_of(name: str) -> dict:
    """Truth of one mixture from its key file: amounts, side products with their tier, product, the drawn scheme."""
    key = json.loads((paths.KEYS / f"{name}.key.json").read_text(encoding="utf-8"))
    sides = [s for s in key["species"] if s["role"] == "by-product"]
    drawn = [line.split(":", 1)[1].strip() for line in (paths.KEYS / f"{name}.scheme.txt").read_text(encoding="utf-8").splitlines()
             if line.startswith(("reagent:", "starting material:", "product:"))]
    return {"truth": {rs.ik14(s["smiles"]): s["amount"] for s in key["species"]},
            "tier": {rs.ik14(s["smiles"]): s.get("app_tier") or "unknown" for s in sides},
            "product": rs.ik14(key["withheld_product"]), "scheme": {rs.ik14(s) for s in drawn} - {None},
            "source": f"OPRD-{key['source_id']}, paper {key['paper_id']}"}


def score(records: Path, names: list[str], emit) -> list[dict]:
    rows = []
    for name in names:
        key = key_of(name)
        truth, side, product = key["truth"], set(key["tier"]), key["product"]
        in_tube = set(truth) | ALWAYS
        emit(f"\n{name} ({key['source']}): {len(truth)} key species, product {truth[product]:.3f}, "
             f"{len(side)} side products at {', '.join(format(truth[k] / truth[product], '.2f') for k in key['tier']) or '-'} of the product")
        emit(f"   {'arm':38s} | dollars  sec | product | side conf/any | verified: all, side | not in mixture: scheme, other (conf/any) | share err | amounts")
        for arm, kind, file in ARMS:
            path = records / name / file
            if not path.exists():
                continue
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            note = ""
            if kind == "no_llm":
                found, dollars, seconds = rs.calls("quick", {"compounds": record.get("compounds") or []}), 0.0, record.get("analysis_seconds")
            else:
                if kind == "chat" and not isinstance(record.get("report"), dict):
                    found, note = {}, record.get("cut") or record.get("stop") or "no JSON in the reply"
                else:
                    found = rs.calls("standalone_plots_tables" if kind == "chat" else kind, record)
                dollars, seconds = record.get("dollars"), record.get("seconds")
            sure = {k for k, v in found.items() if v[0] >= 2}
            listed = {k: v[1] for k, v in found.items()}
            ok = rs.verified(truth, found)
            wrong_sure, wrong_any = sure - in_tube, set(found) - in_tube
            row = dict(tube=name, arm=arm, dollars=dollars, seconds=seconds, n_key=len(truth), n_side=len(side),
                       product=product in sure, sure_key=len(sure & set(truth)), side_sure=len(sure & side), side_any=len(set(found) & side),
                       verified=len(ok), verified_side=len(ok & side),
                       verified_by_tier={t: sum(1 for k in ok & side if key["tier"][k] == t) for t in TIERS},
                       wrong_sure=len(wrong_sure - key["scheme"]), wrong_any=len(wrong_any - key["scheme"]),
                       scheme_sure=len(wrong_sure & key["scheme"]), scheme_any=len(wrong_any & key["scheme"]),
                       share_error=rs.share_error(truth, listed), amounts=sum(1 for k in truth if (listed.get(k) or 0) > 0), note=note)
            rows.append(row)
            cost = f"{dollars:7.2f} {seconds or 0:4.0f}" if dollars is not None else "      -    -"
            error = row["share_error"]
            emit(f"   {arm:38s} | {cost} | {'conf' if row['product'] else 'any' if product in found else 'no':7s} | "
                 f"{row['side_sure']} / {row['side_any']} of {len(side)}    | {row['verified']} of {len(truth)}, {row['verified_side']} of {len(side)}   | "
                 f"{row['scheme_sure']}/{row['scheme_any']}, {row['wrong_sure']}/{row['wrong_any']}                       | "
                 f"{'-' if error is None else format(error, '.3f'):9s} | {row['amounts']} of {len(truth)} {note}")
    return rows


def summary(rows: list[dict], emit) -> None:
    emit("\nTotals. arm | mixtures | verified key species | side products verified / confident / any / present | product confident | "
         "not in the mixture, not in the scheme: confident / any | share error, median (n) | dollars, total (mean, median) | minutes, median")
    for arm, _, _ in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        if not mine:
            continue
        errors = [r["share_error"] for r in mine if r["share_error"] is not None]
        money = [r["dollars"] for r in mine if r["dollars"] is not None]
        seconds = [r["seconds"] for r in mine if r["seconds"]]
        emit(f"   {arm:38s} | {len(mine):2d} | {sum(r['verified'] for r in mine)} of {sum(r['n_key'] for r in mine)} | "
             f"{sum(r['verified_side'] for r in mine)} / {sum(r['side_sure'] for r in mine)} / {sum(r['side_any'] for r in mine)} / {sum(r['n_side'] for r in mine)} | "
             f"{sum(r['product'] for r in mine)} | {sum(r['wrong_sure'] for r in mine)} / {sum(r['wrong_any'] for r in mine)} | "
             f"{statistics.median(errors) if errors else float('nan'):.3f} ({len(errors)}) | "
             f"${sum(money):.2f} (${statistics.mean(money) if money else 0:.2f}, ${statistics.median(money) if money else 0:.2f}) | "
             f"{statistics.median(seconds) / 60 if seconds else float('nan'):.1f}")
        notes = [f"{r['tube']}: {r['note']}" for r in mine if r["note"]]
        if notes:
            emit(f"      scored zero: {'; '.join(notes)}")
    if any("verified_by_tier" in r for r in rows):
        emit("\nSide products verified, by where the app's candidate rules place them:")
        emit(f"   {'arm':38s} | " + " | ".join(TIERS))
        for arm, _, _ in ARMS:
            mine = [r for r in rows if r["arm"] == arm and "verified_by_tier" in r]
            if mine:
                emit(f"   {arm:38s} | " + " | ".join(str(sum(r["verified_by_tier"][t] for r in mine)).center(len(t)) for t in TIERS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, default=paths.RUNS)
    parser.add_argument("--out", type=Path, default=paths.WORK / "scores")
    parser.add_argument("--rows", type=Path)
    parser.add_argument("mixtures", nargs="*")
    args = parser.parse_args()
    lines: list[str] = []

    def emit(line: str = "") -> None:
        print(line)
        lines.append(line)

    names = args.mixtures or [f"O{n:02d}" for n in range(1, 26)]
    absent = [name for name in names if not (args.records / name).is_dir()]
    if absent:
        raise SystemExit(f"No records for {', '.join(absent)} under {args.records}")
    if args.out.resolve().is_relative_to(paths.RESULTS.resolve()):
        raise SystemExit("--out is inside results/, which holds the files the paper cites. Write somewhere else and compare.")
    rows = score(args.records, names, emit)
    if args.rows:
        scored = {row["arm"] for row in rows}
        rows += [row for row in json.loads(args.rows.read_text(encoding="utf-8")) if row["arm"] not in scored and row["tube"] in names]
    summary(rows, emit)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "oprd25_scores.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.out / "oprd25_score.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out / 'oprd25_score.txt'} and {args.out / 'oprd25_scores.json'}")


if __name__ == "__main__":
    main()
