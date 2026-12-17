"""The two arms that run inside the app (Quick analysis, Full Analysis), the prices, and the reply reader shared by
every arm. The key is read from the app's own credential store and is never printed or written."""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

SCHEMA_VERSION = "fig3-v0.4.0"
FULL_WALL_CLOCK_S = 14400
QUICK_MODEL = "claude-opus-5-5"
FULL_MODEL = "claude-fable-5-2"
# US$ per million tokens: input, output, cache write (5 min), cache read
MODEL_RATES = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-fable-5-2": (8.00, 40.00, 10.00, 0.20),
}


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _compute_dollars(in_t: int, out_t: int, cw_t: int, cr_t: int, model: str = FULL_MODEL) -> float:
    r = MODEL_RATES.get(model, MODEL_RATES[FULL_MODEL])
    return round((in_t * r[0] + out_t * r[1] + cw_t * r[2] + cr_t * r[3]) / 1e6, 4)


def _extract_json_report(text: str) -> dict | None:
    if not text:
        return None
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and ("compounds" in obj or "sets" in obj):
                return obj
        except ValueError:
            pass
    dec = json.JSONDecoder()
    best: dict | None = None
    best_len = -1
    idx = 0
    while True:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = dec.raw_decode(text, pos)
            if isinstance(obj, dict):
                if "compounds" in obj or "sets" in obj:
                    return obj
                if (end - pos) > best_len:
                    best = obj
                    best_len = end - pos
            idx = max(pos + 1, end)
        except ValueError:
            idx = pos + 1
    return best


def extract_session_compounds(store_dir: Path) -> list[dict]:
    from reactionnmr import consult
    from reactionnmr.ui.workbench.session import Session

    session = Session(store_dir)
    try:
        out = []
        for row in session.structures():
            if not row.get("listed"):
                continue
            result = row.get("result") or {}
            jline = consult.judged_line(session.store, row["id"]) if row.get("id") else None
            set_members = (jline or {}).get("set") or []
            out.append({
                "name": row.get("name"),
                "smiles": row.get("smiles"),
                "word": result.get("word") or "",
                "amount": result.get("ratio"),
                "set": " / ".join(str(x) for x in set_members) if set_members else "",
                "source": row.get("origin"),
                "role": row.get("role"),
            })
        return out
    finally:
        session.close()


def _iter_unique_experiments(store):
    """Yield (idx, exp, tube_name, tube_role) deduplicating exact (sample_id, data_hash) duplicates."""
    tubes = {t.get("sample_id"): t for t in store.list("tube")}
    seen = set()
    out = []
    for exp in store.list("experiment"):
        sid = exp.get("sample_id") or "sample-1"
        dhash = exp.get("data_hash")
        key = (sid, dhash)
        if key in seen:
            continue
        seen.add(key)
        tb = tubes.get(sid) or {}
        out.append((len(out) + 1, exp, tb.get("name") or sid, tb.get("role") or "reaction"))
    return out


def run_quick_arm(run_dir: Path, sample_id: str) -> dict:
    """Arm 2: Shift Happens Quick (Runner + Consulting two_pass, claude-opus-5-5, medium)."""
    from PySide6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])
    from reactionnmr import consult
    from reactionnmr.adapters import credentials
    from reactionnmr.headless import number_markers
    from reactionnmr.ui.workbench.runner import Consulting, Runner
    from reactionnmr.ui.workbench.session import Session

    key = credentials.get_credential("anthropic")
    assert key, "No Anthropic key in credential store"
    work = run_dir / "quick.rnmr"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(run_dir / "no-model.rnmr", work)

    used_model = consult.QUICK_MODEL
    used_effort = getattr(consult, "TWO_PASS_EFFORT", consult.EFFORT)

    t0 = time.monotonic()
    session = Session(work)
    try:
        ctrl = session.controller
        store = session.store
        consultation = Consulting(session, key)
        ended = {}

        def heard(kind, *values):
            if kind != "progress":
                ended.update(kind=kind, values=values)

        runner_thread = Runner(ctrl, heard, consultation=consultation, analysed=True)
        runner_thread.run()
        runner_thread.cancel(now=True)
        if runner_thread.pool is not None:
            runner_thread.pool.join(timeout=10)
        if ended.get("kind") != "finished":
            raise RuntimeError(f"Quick runner failed: {ended}")
        number_markers(ctrl)
        kept = consultation.kept if isinstance(consultation.kept, dict) else None
        if not kept:
            raise RuntimeError(f"Quick consultation returned {consultation.kept!r}")
        statuses = kept.get("statuses") or []
        if not statuses or any(s not in ("answered", "cut off") for s in statuses):
            raise RuntimeError(f"Quick consultation incomplete: statuses={statuses}")
        smiles = {item["id"]: item.get("smiles") for item in store.list("candidate")}
        kept_compounds = [dict(item, smiles=smiles.get(item["id"])) for item in kept.get("compounds") or []]
        record = store.list("consultation")[-1] if store.list("consultation") else {}
    except Exception:
        session.close()
        shutil.rmtree(work, ignore_errors=True)
        raise
    finally:
        session.close()

    elapsed = round(time.monotonic() - t0, 1)
    session_compounds = extract_session_compounds(work)

    tp_calls = (record.get("two_pass") or {}).get("calls") or []
    if tp_calls:
        in_t = sum(int(c.get("input_tokens") or 0) for c in tp_calls)
        out_t = sum(int(c.get("output_tokens") or 0) for c in tp_calls)
        cw_t = sum(int(c.get("cache_write") or c.get("cache_write_tokens") or 0) for c in tp_calls)
        cr_t = sum(int(c.get("cache_read") or c.get("cache_read_tokens") or 0) for c in tp_calls)
    else:
        in_t = int(record.get("input_tokens") or 0)
        out_t = int(record.get("output_tokens") or 0)
        cw_t = int(record.get("cache_write") or record.get("cache_write_tokens") or 0)
        cr_t = int(record.get("cache_read") or record.get("cache_read_tokens") or 0)

    dollars = float(kept.get("dollars") or _compute_dollars(in_t, out_t, cw_t, cr_t, used_model))
    res = {
        "schema_version": SCHEMA_VERSION,
        "arm": "quick",
        "route": "api",
        "model": used_model,
        "effort": used_effort,
        "sample_id": sample_id,
        "seconds": elapsed,
        "dollars": round(dollars, 4),
        "turns": len(statuses) or 2,
        "statuses": statuses,
        "input_tokens": in_t,
        "output_tokens": out_t,
        "tokens_detail": {"input": in_t, "output": out_t, "cache_write": cw_t, "cache_read": cr_t},
        "compounds": kept_compounds,
        "session_compounds": session_compounds,
    }
    _atomic_write_json(run_dir / "quick.json", res)
    shutil.rmtree(work, ignore_errors=True)
    return res


def run_full_analysis_arm(run_dir: Path, sample_id: str) -> dict:
    """Shift Happens Full Analysis as the app runs it (detailed.run): the app's default model and effort, and its
    second pass on what the first report left open. Dollars, turns and tokens are those of every pass."""
    from PySide6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])
    from reactionnmr import batch, consult, detailed
    from reactionnmr.adapters import credentials
    from reactionnmr.analysis import AnalysisController
    from reactionnmr.store import Store

    key = credentials.get_credential(consult.PROVIDER)
    assert key, "No Anthropic key in credential store"
    work = run_dir / "full.rnmr"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(run_dir / "no-model.rnmr", work)

    t0 = time.monotonic()
    with Store(work) as store:
        ctrl = AnalysisController(store)
        summary = detailed.run(
            ctrl,
            key,
            progress=lambda _p: None,
            cancelled=lambda: (time.monotonic() - t0) > FULL_WALL_CLOCK_S,
            list_structures=lambda items: [batch._or_none(ctrl, item) for item in items],
        )
        saved = detailed.latest(store) or {}
        passes = store.list(detailed.KIND)   # one record per pass; the experiment was copied fresh, so all are this run's

    elapsed = round(time.monotonic() - t0, 1)
    status = (summary or {}).get("status")
    rep = saved.get("report")
    if status != "finished" or not isinstance(rep, dict) or "compounds" not in rep:
        shutil.rmtree(work, ignore_errors=True)
        raise RuntimeError(f"Full Analysis incomplete: status={status}, err={saved.get('error')}")
    in_t, out_t, cw_t, cr_t = (sum(int(one.get(name) or 0) for one in passes)
                               for name in ("input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens"))
    # the summary's cost is every pass's; the saved record of a second pass holds only its own
    dollars = float(summary.get("dollars") or _compute_dollars(in_t, out_t, cw_t, cr_t, FULL_MODEL))
    res = {
        "schema_version": SCHEMA_VERSION,
        "arm": "full_analysis",
        "route": "api",
        "model": saved.get("model") or FULL_MODEL,
        "sample_id": sample_id,
        "seconds": elapsed,
        "dollars": round(dollars, 4),
        "turns": int(summary.get("turns") or 1),
        "passes": len(passes),
        "tokens_detail": {"input": in_t, "output": out_t, "cache_write": cw_t, "cache_read": cr_t},
        "summary": {k: v for k, v in summary.items() if isinstance(v, (str, int, float, bool, type(None)))},
        "report": rep,
        "saved_meta": {k: saved.get(k) for k in ("dollars", "turns", "input_tokens", "output_tokens", "model", "status", "error", "first_pass")},
    }
    _atomic_write_json(run_dir / "full_analysis.json", res)
    shutil.rmtree(work, ignore_errors=True)
    return res

