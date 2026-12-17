"""Every location the benchmark scripts read or write. Nothing else in this repository holds a path.

SHIFT_HAPPENS_SRC         the app's src folder (default: ../Shift-Happens/src beside this repository)
SHIFT_HAPPENS_PREDICTION  the app's prediction runtime (default: <app>/.local/prediction)
SH_BENCH_WORK             where runs are made (default: work/ in this repository; never committed)
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP_SRC = Path(os.environ.get("SHIFT_HAPPENS_SRC", REPO.parent / "Shift-Happens" / "src")).resolve()
PREDICTION = Path(os.environ.get("SHIFT_HAPPENS_PREDICTION", APP_SRC.parent / ".local" / "prediction"))
PYTHON = sys.executable

DATA = REPO / "data"                              # filled by data/fetch.py
OPRD_IMP = DATA / "oprd_imp" / "OPRD_imp.json"
BUNDLES = DATA / "bundles" / "oprd25"             # <mixture>/crude/1..5 and scheme.txt

VIRTUAL = REPO / "benchmarks" / "virtual_crudes"
MANIFEST = VIRTUAL / "oprd25_virtual_crudes.json"
KEYS = VIRTUAL / "keys"                           # <mixture>.key.json (truth) and <mixture>.scheme.txt (what every arm is given)
RESULTS = REPO / "results"

WORK = Path(os.environ.get("SH_BENCH_WORK", REPO / "work"))
RUNS = WORK / "runs"                              # <mixture>/no-model.rnmr, <mixture>/<arm>.json, the same shape as results/mixtures/records
PLAIN = WORK / "plain"                            # <mixture>/: pictures and scheme.txt for the arm without code
OPRD_WORK = WORK / "oprd"                         # pools.json and replies/ of the candidate benchmark
LEDGER = WORK / "ledger.json"


def use_app() -> None:
    """Put the app's code first on the import path, for this process and its children."""
    if not (APP_SRC / "reactionnmr").is_dir():
        raise SystemExit(f"The app's code was not found at {APP_SRC}. Set SHIFT_HAPPENS_SRC to the src folder of Shift-Happens.")
    sys.path.insert(0, str(APP_SRC))
    os.environ["PYTHONPATH"] = str(APP_SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("SHIFT_HAPPENS_PREDICTION", str(PREDICTION))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def environment() -> dict:
    """What a result was computed with: the app's version and the libraries its numbers depend on."""
    import platform
    import tomllib

    import numpy
    import rdkit
    project = APP_SRC.parent / "pyproject.toml"
    app = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"] if project.is_file() else "unknown"
    return {"app": app, "python": platform.python_version(), "rdkit": rdkit.__version__, "numpy": numpy.__version__,
            "platform": platform.system()}
