"""The app's own analysis of one mixture, with no model: a fresh experiment from the bundle, analyzed as the app's
batch does it. No request can leave this process.

    python run_no_model.py <mixture>

Writes work/runs/<mixture>/no-model.rnmr (the analyzed experiment every other arm starts from) and no-model.json.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

paths.use_app()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
mixture = sys.argv[1]
RUN = paths.RUNS / mixture
NOMODEL = RUN / "no-model.rnmr"
BUNDLE = paths.BUNDLES / mixture

from reactionnmr.adapters import credentials  # noqa: E402

credentials.get_credential = lambda provider: None   # nothing here may call out
import reactionnmr  # noqa: E402

assert Path(reactionnmr.__file__).resolve().is_relative_to(paths.APP_SRC), f"wrong code imported: {reactionnmr.__file__}"


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(paths.APP_SRC), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def analyse(controller):
    """Analyze with no model, through the Runner, as the app's batch runs it."""
    from reactionnmr.headless import number_markers
    from reactionnmr.ui.workbench.runner import Runner
    ended = {}

    def heard(kind, *values):
        if kind == "progress":
            print(f"  {values[0]}", flush=True)
        else:
            ended.update(kind=kind, values=values)

    Runner(controller, heard).run()
    number_markers(controller)
    remarks = list(ended.get("values", [[]])[-1])
    if ended.get("kind") == "finished":
        return True, "", remarks
    return False, (ended.get("values") or ["The analysis did not end."])[0], remarks


def compounds(path) -> list[dict]:
    from reactionnmr.ui.workbench.session import Session
    session = Session(path)
    try:
        found = []
        for row in session.structures():
            if not row["listed"]:
                continue
            result = row.get("result") or {}
            found.append({"name": row["name"], "smiles": row["smiles"], "word": result.get("word") or "",
                          "amount": result.get("ratio"), "source": row["origin"], "role": row["role"]})
        return found
    finally:
        session.close()


def main() -> int:
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])   # noqa: F841
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.batch import read_bundle
    from reactionnmr.store import Store

    RUN.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    print(f"{commit()} {mixture}; code from {reactionnmr.__file__}", flush=True)
    if NOMODEL.exists():
        shutil.rmtree(NOMODEL)
    read = read_bundle(BUNDLE, NOMODEL)
    print("bundle:", read["ready"], *read["notes"], sep="\n  ", flush=True)
    if not read["ready"]:
        return 1
    with Store(NOMODEL) as store:
        finished, problem, remarks = analyse(AnalysisController(store))
        seconds = round(time.monotonic() - started, 1)
        print("analysis:", finished, problem, seconds, "s", flush=True)
    record = {"stage": "no-model", "commit": commit(), "reaction": mixture, "when": time.strftime("%Y-%m-%d %H:%M:%S"),
              "analysis_seconds": seconds, "finished": finished, "problem": problem, "notes": read["notes"] + list(remarks),
              "compounds": compounds(NOMODEL)}
    (RUN / "no-model.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    for row in record["compounds"]:
        amount = f"{row['amount']:.3g}" if isinstance(row["amount"], (int, float)) else ""
        print(f"  {row['word'] or '-':12s} {amount:>8} {row['name'][:60]:60s} [{row['source']}]")
    return 0 if finished else 1


if __name__ == "__main__":
    raise SystemExit(main())
