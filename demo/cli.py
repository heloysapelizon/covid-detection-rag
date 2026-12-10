"""python -m demo <youtube-url> — parametric vs evidence veto on one video."""
from __future__ import annotations

import argparse
import json
import sys
import textwrap

from . import settings  # noqa: F401
from .core import analyse, score
from .metrics import PREDICTOR_NAMES, PREDICTORS

MARK = {"FAKE_NEWS": "FLAG", "FAKE_NEWS_WEB": "FLAGw", "NOT_FAKE_NEWS": "ok",
        "NOT_FAKE_NEWS_WEB": "okw", "NO_EVIDENCE": "--", "UNVERIFIABLE": "--",
        "ERROR": "ERR"}


def _ts(s):
    return "" if s is None else f"{int(s // 60)}:{int(s % 60):02d}"


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "fake" if v else "not fake"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def print_report(result: dict, scored: dict) -> None:
    v, rows, m = result["video"], scored["rows"], scored["metrics"]
    gold = m["gold"]
    print("=" * 78)
    print(f"{(v.get('title') or '')[:76]}")
    print(f"{v.get('channel', '')} | {v.get('url', '')}")
    print(f"transcript: {v.get('transcript_source')}  ({result['words']} words, "
          f"{len(rows)} windows)   model: {result['run'].get('model')}   "
          f"web: {result['run'].get('web_backend')}   engine: {result['run']['engine']}")
    print(f"overlap veto: {'on' if m['overlap_veto'] else 'off'}   gold: "
          + (f"{_fmt(gold['label_fake_news'])} ({gold.get('split')}, "
             f"{gold.get('confidence')})" if gold else "none"))
    print("=" * 78)

    print("\nwindow  time    truth  parametric  evidence    veto   fate")
    for r in rows:
        print(f"  {r['window']:>3}  {_ts(r['start_s']):>6}  {r['truth']:>5}  "
              f"{MARK.get(r['param_verdict'], r['param_verdict']):>10}  "
              f"{MARK.get(r['evid_verdict'], r['evid_verdict']):>8}  "
              f"{'FLAG' if r['flag']['veto'] else '':>6}   {r['fate']}")

    print("\nVIDEO-LEVEL")
    for k in PREDICTORS:
        p = m["predictors"][k]
        ok = "" if p["video_correct"] is None else ("  correct" if p["video_correct"] else "  WRONG")
        print(f"  {PREDICTOR_NAMES[k]:22} {p['flags']:>3} flagged windows -> "
              f"{_fmt(p['video_pred_fake'])}{ok}")

    f = m["fp_focus"]
    print("\nFALSE-POSITIVE WINDOWS (parametric -> evidence veto)")
    if m["window_truth_available"]:
        print(f"  FP windows          {_fmt(f['fp_windows_parametric'])} -> {_fmt(f['fp_windows_veto'])}"
              f"   (removed {_fmt(f['fp_windows_removed'])}, reduction {_fmt(f['fp_reduction'])})")
        for k in ("parametric", "veto"):
            p = m["predictors"][k]
            print(f"  {PREDICTOR_NAMES[k]:20} window FPR {_fmt(p['fpr_windows'])}  "
                  f"specificity {_fmt(p['specificity_windows'])}  "
                  f"claim-window recall {_fmt(p['recall_windows'])}")
        if f["tp_windows_parametric"] is not None:
            print(f"  TP windows kept     {_fmt(f['tp_windows_veto'])}/{_fmt(f['tp_windows_parametric'])}"
                  f"   (retention {_fmt(f['tp_retention'])})")
        print(f"  veto precision      {_fmt(f['veto_precision'])}   "
              f"({f['vetoes']} vetoes, {f['vetoes_off_claim']} off-claim)")
        if f["fp_fates"]:
            print("  what the evidence arm did with each parametric FP window:")
            for k, c in f["fp_fates"].items():
                print(f"    {c:>3}  {k}")
        if f["fp_param_stance"]:
            print(f"  parametric stance on FP windows: {f['fp_param_stance']}")
    else:
        print("  no window ground truth for this video (pass --label/--claim to supply one)")
        print(f"  parametric flags {m['predictors']['parametric']['flags']}, "
              f"vetoed {f['vetoes']} (candidate false positives)")
        for k, c in f["all_flag_fates"].items():
            print(f"    {c:>3}  {k}")
    print(f"  median retrieval similarity: cleared {_fmt(f['median_similarity_cleared'])}"
          f" vs kept {_fmt(f['median_similarity_kept'])}")

    a = m["arms"]
    print("\nARMS")
    print(f"  parametric verdicts {a['param_verdicts']}")
    print(f"  evidence verdicts   {a['evid_verdicts']}")
    print(f"  evidence abstention {_fmt(a['evid_abstention_rate'])}   web share "
          f"{_fmt(a['evid_web_share'])}   errors {a['errors']}")
    print(f"  flag agreement {_fmt(a['flag_agreement'])}   Cohen's kappa {_fmt(a['flag_kappa'])}")
    if m.get("reproduction"):
        print(f"  agreement with the reported run: {m['reproduction']}")

    print("\nPARAMETRIC FLAGS AND WHAT THE EVIDENCE SAID")
    for r in rows:
        if not r["flag"]["parametric"]:
            continue
        status = "KEPT" if r["flag"]["veto"] else "VETOED"
        print(f"--- window {r['window']} [{_ts(r['start_s'])}] truth={r['truth']}  {status} "
              f"({r['fate']})")
        for label, txt in (("phrase", r["param_phrase"]), ("param reason", r["param_reason"]),
                           ("evidence reason", r["evid_reason"])):
            if txt:
                print(textwrap.fill(txt, 74, initial_indent=f"  {label}: ",
                                    subsequent_indent="    "))
        if r["evid_source"]:
            print(f"  source: {r['evid_source']}  (sim {r['evid_similarity']})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m demo", description=__doc__)
    ap.add_argument("url", help="YouTube link or video id")
    ap.add_argument("--engine", choices=("live", "replay"), default="live",
                    help="live: call the model now; replay: the reported run's verdicts")
    ap.add_argument("--transcript", choices=("auto", "stored", "live"), default="auto",
                    help="auto: dataset transcript, else one cached by an earlier live run, else yt-dlp + Whisper; "
                         "live: always transcribe again")
    ap.add_argument("--web", default="auto", help="auto | tavily | duckduckgo | none")
    ap.add_argument("--workers", type=int, default=6, help="parallel model calls")
    ap.add_argument("--max-minutes", type=int, default=None,
                    help="transcribe only the first N minutes (default: the protocol's 12; 0 = whole video)")
    ap.add_argument("--no-overlap-veto", action="store_true")
    ap.add_argument("--label", choices=("fake", "not-fake"), help="override / supply the video label")
    ap.add_argument("--claim", default="", help="annotated false phrase (fake videos; '...' separates parts)")
    ap.add_argument("--cached", action="store_true", help="reuse demo/cache/<id>_<engine>.json if present")
    ap.add_argument("--json", metavar="FILE", help="also write result + metrics here")
    args = ap.parse_args(argv)

    gold = None
    if args.label:
        gold = {"label_fake_news": args.label == "fake", "flagged_phrase": args.claim,
                "split": "manual", "confidence": "user"}

    def progress(done, total, arm, n, verdict):
        print(f"\r  {done}/{total}  {arm:10} w{n:<3} {verdict:18}", end="", file=sys.stderr, flush=True)

    result = analyse(args.url, engine=args.engine, transcript_mode=args.transcript,
                     web=args.web, workers=args.workers, max_minutes=args.max_minutes,
                     gold_override=gold, progress=progress, use_cache=args.cached)
    print(file=sys.stderr)
    scored = score(result, overlap=not args.no_overlap_veto, gold_override=gold)
    print_report(result, scored)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({**result, **scored}, fh, ensure_ascii=False, indent=1)
        print(f"\nwritten to {args.json}")
    return 0
