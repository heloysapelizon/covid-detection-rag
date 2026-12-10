"""One call from a YouTube link to the full demo result (shared by the CLI and the app)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import settings  # noqa: F401 — must precede the rag imports

from rag import config as rag_config

from .arms import run_live, run_replay
from .metrics import agreement_with, build_table, compute
from .source import get_record, gold_label, video_id_from, window_times

CACHE_DIR = Path(__file__).resolve().parent / "cache"


def cache_path(video_id: str, engine: str) -> Path:
    return CACHE_DIR / f"{video_id}_{engine}.json"


def analyse(url: str, engine: str = "live", transcript_mode: str = "auto",
            web: str = "auto", workers: int = 4, max_minutes: int | None = None,
            gold_override: dict | None = None, log=print, progress=None,
            use_cache: bool = False) -> dict:
    """engine: 'live' (call the model now) or 'replay' (the reported run's verdicts).

    Returns the raw arm verdicts plus metadata. Metrics are computed by
    `score`, so the overlap-veto toggle does not need another model call.
    """
    vid = video_id_from(url)
    cp = cache_path(vid, engine)
    if use_cache and cp.exists():
        log(f"loaded cached run {cp.name}")
        return json.loads(cp.read_text(encoding="utf-8"))

    t0 = time.time()
    if engine == "replay":
        arms = run_replay(vid)
        if arms is None:
            raise RuntimeError(f"no stored {rag_config.LLAMA_MODEL} run covers {vid}; "
                               "use the live engine")
        record = get_record(vid, mode="stored", log=log)
    else:
        record = get_record(url, mode=transcript_mode, max_minutes=max_minutes, log=log)
        log(f"{len(record['transcript'].split())} words -> judging windows with "
            f"{rag_config.LLAMA_MODEL} ...")
        arms = run_live(record["transcript"], published=record.get("published_at"),
                        web=web, workers=workers, progress=progress)

    gold = gold_override if gold_override is not None else gold_label(vid)
    n_words = len(record["transcript"].split())
    times = window_times(record.get("segments") or [], n_words,
                         rag_config.CLAIM_WINDOW_WORDS, rag_config.CLAIM_STRIDE_WORDS)
    result = {
        "video": {k: record.get(k) for k in (
            "video_id", "url", "title", "channel", "published_at", "split",
            "transcript_source", "transcript_status", "live_error")},
        "transcript": record["transcript"],
        "words": n_words,
        "window_times": times,
        "gold": gold,
        "parametric": arms["parametric"],
        "evidence": arms["evidence"],
        "run": {**arms["run"], "engine": engine, "seconds": round(time.time() - t0, 1),
                "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
    }
    if engine == "live":
        result["reference"] = run_replay(vid)   # the reported run, when there is one

    errors = sum(r.get("verdict") == "ERROR"
                 for arm in ("parametric", "evidence") for r in arms[arm])
    result["run"]["errors"] = errors
    if errors:
        # Never cache a run with failed calls: "reuse cached run" would replay it.
        log(f"{errors} model call(s) failed — result not cached; run again")
    else:
        CACHE_DIR.mkdir(exist_ok=True)
        cp.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def score(result: dict, overlap: bool = True, gold_override: dict | None = None) -> dict:
    """Window table + metrics for a stored result."""
    # The current label wins over the one saved with the run, so a video labelled
    # after it was run (demo/labels.json) is scored without calling the model again.
    if gold_override is not None:
        gold = gold_override
    else:
        gold = gold_label(result["video"]["video_id"]) or result.get("gold")
    rows = build_table(result["parametric"], result["evidence"], result["transcript"],
                       gold, overlap=overlap, times=result.get("window_times"))
    m = compute(rows, gold)
    m["reproduction"] = agreement_with(rows, result.get("reference"))
    m["overlap_veto"] = overlap
    return {"rows": rows, "metrics": m}
