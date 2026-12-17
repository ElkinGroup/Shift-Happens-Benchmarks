"""Prepare mixtures for the model arms. Makes no request.

  1. run_no_model.py on each mixture, three at a time, each with its own settings folders
  2. make_plain_inputs.py: the pictures for the arm without code

    python prep_oprd_batch.py [O01 O02 ...]      (default: all 25)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

HERE = Path(__file__).resolve().parent


def run_no_model(tube: str) -> tuple[str, bool, float, str]:
    run_dir = paths.RUNS / tube
    record = run_dir / "no-model.json"
    if record.exists() and (run_dir / "no-model.rnmr" / "analysis.sqlite").exists() and json.loads(record.read_text(encoding="utf-8")).get("finished"):
        return tube, True, 0.0, "already done"
    settings = paths.WORK / "settings" / tube
    for sub in ("s", "l", "c"):
        (settings / sub).mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "SHIFT_HAPPENS_SRC": str(paths.APP_SRC),
        "SHIFT_HAPPENS_PREDICTION": str(paths.PREDICTION),
        "SH_BENCH_WORK": str(paths.WORK),
        "SH_PRIVATE_WORKERS": "1",
        "SHIFT_HAPPENS_SETTINGS": str(settings / "s"),
        "SHIFT_HAPPENS_LIBRARY": str(settings / "l"),
        "SHIFT_HAPPENS_COSTS": str(settings / "c"),
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
        "QT_QPA_PLATFORM": "offscreen",
    })
    began = time.monotonic()
    log_path = run_dir / "no-model.log"
    with open(log_path, "w", encoding="utf-8") as log:
        done = subprocess.run([paths.PYTHON, "-B", str(HERE / "run_no_model.py"), tube], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-3:]
    return tube, done.returncode == 0, round(time.monotonic() - began, 1), " | ".join(tail)


def main() -> None:
    tubes = sys.argv[1:] or [f"O{n:02d}" for n in range(1, 26)]
    missing = [t for t in tubes if not (paths.BUNDLES / t / "scheme.txt").exists()]
    if missing:
        raise SystemExit(f"No bundle for {missing} under {paths.BUNDLES}. Run data/fetch.py or build_oprd25_tubes.py first.")
    print(f"No-model analysis of {tubes} (three at a time)...", flush=True)
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for tube, ok, seconds, message in pool.map(run_no_model, tubes):
            print(f"  {tube}: ok={ok} ({seconds}s) | {message[:160]}", flush=True)
            if not ok:
                failures.append(tube)
    if failures:
        raise SystemExit(f"The no-model analysis failed for {failures}; see work/runs/<mixture>/no-model.log")
    made = subprocess.run([paths.PYTHON, "-B", str(HERE / "make_plain_inputs.py"), *tubes], capture_output=True, text=True)
    print(made.stdout, flush=True)
    if made.returncode != 0:
        print(made.stderr, flush=True)
        raise SystemExit(made.returncode)
    for tube in tubes:
        folder = paths.PLAIN / tube
        pictures = len(list(folder.glob("*.png")))
        if pictures < 10 or not (folder / "scheme.txt").exists():
            raise SystemExit(f"The plain inputs of {tube} are incomplete: {pictures} pictures in {folder}")
    print("Prepared.", flush=True)


if __name__ == "__main__":
    main()
