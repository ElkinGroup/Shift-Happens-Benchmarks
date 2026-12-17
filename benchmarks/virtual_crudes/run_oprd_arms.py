"""Run the model arms on the mixtures, several at a time. EVERY RUN HERE IS BILLED.

    python run_oprd_arms.py opus  [O01 O02 ...]     pictures, Quick analysis (about US$0.60 a mixture)
    python run_oprd_arms.py fable [O01 O02 ...]     the two Fable + code baselines and Full Analysis (about US$19 a mixture)

Default: all 25 mixtures. prep_oprd_batch.py must have run first. A finished record is never run again.
Stops: a baseline is cut at STOP dollars; Full Analysis is held to FULL_HOLD dollars through its time limit.
"""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

HERE = Path(__file__).resolve().parent
CAP = "480"
STOP = "25"
FULL_HOLD = "19.0"


def run_one(tube: str, arms: str, delay: float = 0.0) -> tuple[str, str, int, float, str]:
    if delay > 0:
        time.sleep(delay)
    env = os.environ.copy()
    env.update({
        "SHIFT_HAPPENS_SRC": str(paths.APP_SRC), "SHIFT_HAPPENS_PREDICTION": str(paths.PREDICTION), "SH_BENCH_WORK": str(paths.WORK),
        "SH_PRIVATE_WORKERS": "1", "QT_QPA_PLATFORM": "offscreen",
        "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
    })
    log_path = paths.RUNS / tube / f"log_{arms.replace(',', '_')}.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log:
        done = subprocess.run([paths.PYTHON, "-B", str(HERE / "run_arm.py"), "--arms", arms, "--tubes", tube, "--cap", CAP,
                               "--stop", STOP, "--full-hold", FULL_HOLD, "--go"], env=env, stdout=log, stderr=subprocess.STDOUT)
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return tube, arms, done.returncode, round(time.monotonic() - began, 1), " | ".join(lines[-3:])


def together(jobs, workers):
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for tube, arms, code, seconds, tail in pool.map(lambda job: run_one(*job), jobs):
            print(f"  {tube} [{arms}] rc={code} ({seconds}s) | {tail[:200]}", flush=True)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("opus", "fable"):
        raise SystemExit(__doc__)
    tubes = sys.argv[2:] or [f"O{n:02d}" for n in range(1, 26)]
    if sys.argv[1] == "opus":
        together([(t, "chat_opus_pic", i * 1.5) for i, t in enumerate(tubes)], 5)
        together([(t, "quick", i * 3.0) for i, t in enumerate(tubes)], 3)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as each:
            each.submit(together, [(t, "chat_fable", i * 4.0) for i, t in enumerate(tubes)], 5)
            each.submit(together, [(t, "chat_fable_fields", i * 4.0) for i, t in enumerate(tubes)], 5)
            each.submit(together, [(t, "full_analysis", i * 10.0) for i, t in enumerate(tubes)], 3)


if __name__ == "__main__":
    main()
