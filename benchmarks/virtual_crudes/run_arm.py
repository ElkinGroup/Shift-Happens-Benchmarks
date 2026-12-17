"""One arm on one or more mixtures, under one dollar cap shared by every process that runs this script.
Nothing is sent unless --go is given. Each run costs money: US$5 to 9 a mixture for each of the three Fable arms.
   python run_arm.py --arms chat_fable --tubes O01,O02 [--go]
Arms
  chat_fable         Fable 5.2, code execution, high effort: zip of the raw Bruker folders + scheme.txt, one sentence (ASK)
  chat_fable_fields  the same, asked for the fields of the app's report (prompt_fields.txt)
  chat_opus_pic      Opus 5.5, no code, medium effort: spectrum pictures + scheme text, one sentence
  quick              the app's Quick analysis, as the app runs it
  full_analysis      the app's Full Analysis, as the app runs it (model and effort are the app's defaults)
Records go to work/runs/<mixture>/<arm>.json. The key is read by the app's own credential store (enter it in the app
first) and is never printed or written here."""
import argparse
import base64
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--arms", required=True)
ap.add_argument("--tubes", required=True)
ap.add_argument("--cap", type=float, default=25.0)
ap.add_argument("--stop", type=float, default=25.0, help="dollars at which a Fable chat run is cut")
ap.add_argument("--full-hold", type=float, default=19.0, help="dollars held for a Full Analysis run; sets its time limit")
ap.add_argument("--go", action="store_true")
args = ap.parse_args()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

LEDGER, LOCK = paths.LEDGER, paths.LEDGER.with_suffix(".lock")
STOP = args.stop
FULL_RATE = 0.0091  # highest dollars per second of Full analysis in 133 saved API records
# Dollars held back while a job runs (the most it may cost).
WORST = {"full_analysis": args.full_hold, "chat_fable": STOP + 1.5, "chat_fable_fields": STOP + 1.5, "chat_opus_pic": 0.45, "quick": 1.3}
ASK = ("Tell me what compounds are in these spectra, assign their signals, and quantify their molar amounts from the "
       "provided files and reaction scheme. End your reply with the answer as JSON in this shape: "
       '{"unit": "<reference compound = 1.0>", "compounds": [{"name": "...", "smiles": "SMILES", "amount": 0.0, '
       '"confidence": "certain | probable | possible", "assignments": [{"atoms": "...", "nucleus": "...", "shift": "..."}]}]}')

PROMPT = {"chat_fable": ASK, "chat_fable_fields": (Path(__file__).parent / "prompt_fields.txt").read_text(encoding="utf-8")}

paths.use_app()
import app_arms as rb  # noqa: E402
import reactionnmr  # noqa: E402

assert Path(reactionnmr.__file__).resolve().is_relative_to(paths.APP_SRC), reactionnmr.__file__
paths.WORK.mkdir(parents=True, exist_ok=True)


def ledger(change):
    """Run change(rows) with the ledger locked against the other processes; write the rows back."""
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            time.sleep(0.2)
    try:
        rows = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else []
        result = change(rows)
        LEDGER.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        return result
    finally:
        os.close(fd)
        os.remove(LOCK)


def reserve(tube, arm):
    """Hold back the job's worst case, or return None when that could cross the cap."""
    def change(rows):
        spent = sum(row["dollars"] for row in rows)
        worst = WORST[arm]
        if spent + worst > args.cap + 1e-9:
            return None
        rows.append({"tube": tube, "arm": arm, "dollars": worst, "state": "running"})
        return worst
    return ledger(change)


def settle(tube, arm, row):
    def change(rows):
        for i, old in enumerate(rows):
            if old["tube"] == tube and old["arm"] == arm and old.get("state") == "running":
                rows[i] = row
                return
        rows.append(row)
    ledger(change)


def client():
    import anthropic
    from reactionnmr import consult
    from reactionnmr.adapters import credentials
    key = credentials.get_credential(consult.PROVIDER)
    assert key, "No Anthropic key in the credential store"
    return anthropic.Anthropic(api_key=key, timeout=3600, max_retries=2)


def counts_of(usage):
    return [int(getattr(usage, name, 0) or 0) for name in
            ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]


def chat_fable(tube, run_dir, arm):
    """One message: the zip and the arm's request. The stream is watched and closed at STOP dollars; a request whose
    connection drops is sent again (four attempts)."""
    bundle = paths.BUNDLES / tube
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(bundle).as_posix())
    zip_path = run_dir / "upload.zip"
    zip_path.write_bytes(buffer.getvalue())
    prompt = "The attached zip holds the raw NMR data (Bruker folders) and the reaction scheme (scheme.txt).\n\n" + PROMPT[arm]
    from reactionnmr.detailed import FALLBACKS
    import anthropic
    api, zip_id = client(), None
    messages, calls, container, totals, cut, dropped = [], [], None, [0, 0, 0, 0], None, []
    began, known, final = time.monotonic(), 0.0, None
    try:
        zip_id = api.files.upload(file=zip_path).id
        messages.append({"role": "user", "content": [{"type": "container_upload", "file_id": zip_id}, {"type": "text", "text": prompt}]})
        for _ in range(40):
            request = dict(model=rb.FULL_MODEL, max_tokens=64000, messages=messages, output_config={"effort": "high"},
                           thinking={"type": "adaptive", "display": "summarized"},
                           tools=[{"type": "code_execution_20260521", "name": "code_execution"}],
                           betas=["server-side-fallback-2026-07-01"], fallbacks=FALLBACKS, cache_control={"type": "ephemeral"})
            if container:
                request["container"] = container
            for attempt in range(4):
                asked, result_chars, context_chars, reads, seen = time.monotonic(), 0, len(prompt), 0.0, None
                try:
                    with api.beta.messages.stream(**request) as stream:
                        for event in stream:
                            kind = getattr(event, "type", "")
                            if kind == "content_block_start" and "tool_result" in getattr(event.content_block, "type", ""):
                                size = len(event.content_block.model_dump_json())
                                result_chars += size
                                context_chars += size
                                reads += context_chars / 2.5 * 0.2e-6  # the next step reads the whole context again
                            elif kind == "content_block_delta":
                                delta = event.delta
                                context_chars += len(getattr(delta, "text", "") or getattr(delta, "thinking", "") or getattr(delta, "partial_json", "") or "")
                            elif kind == "message_delta" and getattr(event, "usage", None) is not None:
                                seen = rb._compute_dollars(*counts_of(event.usage), rb.FULL_MODEL)
                            # 0.0058 dollars a second: the highest realized rate of the three finished vial runs
                            guess = (time.monotonic() - asked) * 0.0058 + result_chars / 2.5 * 10e-6 + reads
                            if known + max(guess, seen or 0.0) >= STOP:
                                cut = f"cut at the {STOP:.2f} dollar stop (estimate {known + max(guess, seen or 0.0):.2f})"
                                cut_estimate = round(known + max(guess, seen or 0.0), 4)
                                break
                        if not cut:
                            final = stream.get_final_message()
                    break
                except Exception as error:
                    # a dropped connection (the client's own error, a socket error, or the transport's read error);
                    # the dropped attempt is billed but not counted here: "dropped" in the record says it happened
                    lost = isinstance(error, (anthropic.APIConnectionError, OSError)) or "httpx" in type(error).__module__
                    if not lost or attempt == 3:
                        raise
                    dropped.append(f"{type(error).__name__} after {time.monotonic() - asked:.0f} s")
            if cut:
                break
            counts = counts_of(final.usage)
            totals = [a + b for a, b in zip(totals, counts)]
            known = round(known + rb._compute_dollars(*counts, rb.FULL_MODEL), 4)
            calls.append({"seconds": round(time.monotonic() - asked, 1), "stop": final.stop_reason, "tokens": counts, "model": final.model})
            container = getattr(getattr(final, "container", None), "id", None) or container
            messages.append({"role": "assistant", "content": final.content})
            if final.stop_reason != "pause_turn":
                break
    finally:
        if zip_id:
            try:
                api.files.delete(zip_id)
            except Exception:
                pass
    # the whole exchange is kept (code steps, tool results, text)
    rb._atomic_write_json(run_dir / f"{arm}_transcript.json", {"prompt": prompt, "cut": cut, "calls": calls, "dropped": dropped, "turns": [
        {"role": m["role"], "content": [x if isinstance(x, dict) else x.model_dump(mode="json") for x in m["content"]]} for m in messages]})
    reply = "" if cut or final is None else "".join(b.text for b in final.content if getattr(b, "type", "") == "text")
    steps = sum(1 for m in messages[1:] for b in m["content"] if getattr(b, "type", "") == "server_tool_use")
    return {"arm": arm, "model": rb.FULL_MODEL, "effort": "high", "tube": tube, "seconds": round(time.monotonic() - began, 1),
            "dollars": cut_estimate if cut else known, "dollars_exact": not cut and not dropped, "cut": cut, "dropped": dropped, "code_steps": steps,
            "tokens_detail": dict(zip(("input", "output", "cache_write", "cache_read"), totals)), "calls": calls,
            "zip_mb": round(zip_path.stat().st_size / 1e6, 2), "reply": reply, "report": rb._extract_json_report(reply)}


def chat_opus(tube):
    """One message: the pictures a chemist would paste, the scheme, the sentence."""
    folder = paths.PLAIN / tube
    pictures = sorted(folder.glob("*.png"))
    assert pictures, folder
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": base64.standard_b64encode(p.read_bytes()).decode("ascii")}} for p in pictures]
    text = ("The attached pictures show the NMR spectra of the sample (" + ", ".join(p.stem for p in pictures) + ").\n\n"
            "Reaction scheme:\n" + (folder / "scheme.txt").read_text(encoding="utf-8-sig") + "\n\n")
    content.append({"type": "text", "text": text + ASK})
    began = time.monotonic()
    resp = client().beta.messages.create(model=rb.QUICK_MODEL, max_tokens=int(os.environ.get("OPUS_MAX_TOKENS", 16000)), output_config={"effort": "medium"},
                                         thinking={"type": "adaptive", "display": "summarized"},
                                         messages=[{"role": "user", "content": content}])
    counts = counts_of(resp.usage)
    reply = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    return {"arm": "chat_opus_pic", "model": resp.model, "effort": "medium", "tube": tube,
            "seconds": round(time.monotonic() - began, 1), "dollars": rb._compute_dollars(*counts, rb.QUICK_MODEL), "dollars_exact": True,
            "stop": resp.stop_reason, "pictures": len(pictures),
            "tokens_detail": dict(zip(("input", "output", "cache_write", "cache_read"), counts)), "reply": reply,
            "report": rb._extract_json_report(reply)}


print(f"app code: {reactionnmr.__file__}\ncap ${args.cap:.2f}; in the ledger now ${ledger(lambda rows: sum(r['dollars'] for r in rows)):.2f}", flush=True)
for arm in args.arms.split(","):
    for tube in args.tubes.split(","):
        run_dir = paths.RUNS / tube
        done = run_dir / f"{arm}.json"
        if done.exists():
            print("have", tube, arm)
            continue
        if not args.go:
            print("would run", tube, arm, "holding back", WORST[arm])
            continue
        held = reserve(tube, arm)
        if held is None:
            print(f"STOP before {tube} {arm}: its worst case could cross the ${args.cap:.2f} cap", flush=True)
            sys.exit(0)
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            if arm in PROMPT:
                res = chat_fable(tube, run_dir, arm)
            elif arm == "chat_opus_pic":
                res = chat_opus(tube)
            else:
                assert (run_dir / "no-model.rnmr").exists(), f"run prep_oprd_batch.py {tube} first"
                if arm == "quick":
                    res = rb.run_quick_arm(run_dir, tube)
                else:
                    rb.FULL_WALL_CLOCK_S = int(held / FULL_RATE)
                    res = rb.run_full_analysis_arm(run_dir, tube)
            if arm.startswith("chat"):
                rb._atomic_write_json(done, res)
            row = {"tube": tube, "arm": arm, "dollars": float(res["dollars"]), "seconds": res.get("seconds"),
                   "tokens": res.get("tokens_detail"), "note": res.get("cut")}
        except Exception as error:  # the spend of a failed job is unknown: the worst case stays in the ledger
            row = {"tube": tube, "arm": arm, "dollars": held, "failed": f"{type(error).__name__}: {str(error)[:300]}"}
        settle(tube, arm, row)
        print(row, flush=True)
print(f"in the ledger now ${ledger(lambda rows: sum(r['dollars'] for r in rows)):.2f}")
