"""From a YouTube link to a transcript: stored (the evaluated text) or live (yt-dlp + Whisper)."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
YOUTUBE = ROOT / "data" / "youtube"
LABELS = ROOT / "data" / "labels"

# Transcribed datasets, searched in order. The first is the held-out test set.
TRANSCRIBED = [
    ("test", YOUTUBE / "covid_vaccine_videos_transcribed.json"),
    ("dev2_mirror", YOUTUBE / "covid_vaccine_videos_dev2_mirror_selected_transcribed.json"),
    ("dev2_uncovered", YOUTUBE / "covid_vaccine_videos_dev2_uncovered_selected_transcribed.json"),
    ("dev1", YOUTUBE / "covid_vaccine_videos_dev_selected_transcribed.json"),
]
LABEL_FILES = [("test", LABELS / "ground_truth.json"),
               ("dev", LABELS / "dev_ground_truth.json"),
               # demo-only labels of new videos, per window (not in the thesis figures)
               ("demo", Path(__file__).resolve().parent / "labels.json")]
# Live transcripts of new videos are kept here, so a re-run (other web backend,
# other label) does not download and transcribe the video again.
TRANSCRIPT_CACHE = Path(__file__).resolve().parent / "cache"


def protocol_minutes() -> int:
    """The transcription cap of the evaluated protocol (transcribe/config.TRANSCRIBE_MAX_S)."""
    from transcribe.config import TRANSCRIBE_MAX_S
    return TRANSCRIBE_MAX_S // 60


def _transcript_cache(video_id: str) -> Path:
    return TRANSCRIPT_CACHE / f"{video_id}_transcript.json"


def cached_transcript(video_id: str) -> dict | None:
    rec = _read(_transcript_cache(video_id))
    if rec and rec.get("transcript"):
        return {**rec, "transcript_source": rec["transcript_source"] + ", cached"}
    return None

_ID = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})")


def video_id_from(url_or_id: str) -> str:
    """Accept any common YouTube URL form, or a bare 11-character id."""
    s = (url_or_id or "").strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    m = _ID.search(s)
    if not m:
        raise ValueError(f"not a YouTube link or video id: {url_or_id!r}")
    return m.group(1)


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def stored_record(video_id: str) -> dict | None:
    """The transcript the experiments used, if this video is in a collected set."""
    for split, path in TRANSCRIBED:
        rows = _read(path) or []
        rows = rows if isinstance(rows, list) else rows.get("videos", [])
        for r in rows:
            if r.get("video_id") == video_id and r.get("transcript") \
                    and str(r.get("transcript_status", "")).startswith("ok"):
                return {**r, "split": split, "transcript_source": "stored"}
    return None


def gold_label(video_id: str) -> dict | None:
    """The hand label (video level + annotated phrase), if the video was annotated."""
    for split, path in LABEL_FILES:
        payload = _read(path) or {}
        for it in payload.get("items", []):
            if it.get("video_id") == video_id:
                return {"split": split,
                        "label_fake_news": bool(it.get("label_fake_news")),
                        "flagged_phrase": it.get("flagged_phrase") or "",
                        "narrative": it.get("narrative", ""),
                        "confidence": it.get("confidence", ""),
                        "window_labels": it.get("window_labels"),
                        "source": f"{path.relative_to(ROOT)}"}
    return None


def live_record(video_id: str, max_minutes: int | None = None, whisper_size: str | None = None,
                log=print) -> dict:
    """Download the audio and transcribe it with the thesis settings, keeping segments.

    max_minutes None = the protocol cap (12 min, as the test set was transcribed);
    0 = the whole video.
    Raises RuntimeError with the pipeline's status string when it cannot.
    """
    try:
        import yt_dlp  # noqa: F401
        import faster_whisper  # noqa: F401
    except ImportError as e:
        raise RuntimeError(f"live transcription needs {e.name}: pip install -r demo/requirements.txt") from e
    import yt_dlp

    from transcribe.audio import download_audio, ffmpeg_available
    from transcribe.config import MAX_DURATION_S, MODEL_SIZE
    from transcribe.whisper import load_model, transcribe_audio

    if max_minutes is None:
        max_minutes = protocol_minutes()

    if not ffmpeg_available():
        raise RuntimeError("ffmpeg is not on PATH (needed to extract audio)")

    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
            info = ydl.extract_info(url, download=False) or {}
    except Exception as e:  # noqa: BLE001 — yt-dlp raises many types
        raise RuntimeError(f"metadata_error: {type(e).__name__}: {str(e)[:160]}") from e
    duration = info.get("duration") or 0
    if duration > MAX_DURATION_S:
        raise RuntimeError(f"skipped_too_long ({duration // 60} min > {MAX_DURATION_S // 60} min)")

    span = f"first {max_minutes} of {duration // 60} min" if max_minutes and duration > max_minutes * 60 \
        else f"{duration // 60} min"
    log(f"downloading audio: {info.get('title', video_id)[:70]} ({span})")
    wav, status = download_audio(video_id, max_duration_s=MAX_DURATION_S,
                                 transcribe_max_s=max_minutes * 60)
    if wav is None:
        raise RuntimeError(status)

    size = whisper_size or MODEL_SIZE
    log(f"transcribing with faster-whisper '{size}' (VAD on) — roughly 0.2–0.5x the video "
        "length on a laptop CPU...")
    model = load_model(size, verbose=False)
    _patch_wav_decoding()
    text, tstatus, meta, segments = transcribe_audio(model, wav)
    if tstatus.startswith("transcribe_error"):
        _raise_real_transcribe_error(model, wav, tstatus)   # keeps the wav for a retry
    wav.unlink(missing_ok=True)
    if not tstatus.startswith("ok"):
        raise RuntimeError(f"{tstatus} (the pipeline only judges English speech)"
                           if tstatus.startswith("skipped_language") else tstatus)

    up = info.get("upload_date") or ""
    published = f"{up[:4]}-{up[4:6]}-{up[6:8]}" if len(up) == 8 else ""
    record = {
        "video_id": video_id,
        "url": url,
        "title": info.get("title", ""),
        "channel": info.get("channel") or info.get("uploader", ""),
        "published_at": published,
        "transcript": text,
        "transcript_status": status if status.startswith("ok_capped") else tstatus,
        "segments": segments,
        "audio_duration_s": meta.get("duration_s"),
        "detected_language": meta.get("language"),
        "split": "",
        "transcript_source": f"live (faster-whisper {size}, "
                             + (f"first {max_minutes} min)" if max_minutes else "whole video)"),
    }
    TRANSCRIPT_CACHE.mkdir(exist_ok=True)
    _transcript_cache(video_id).write_text(json.dumps(record, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    log(f"transcript saved to demo/cache/{video_id}_transcript.json")
    return record


def _patch_wav_decoding() -> None:
    """faster-whisper 1.2.1 opens audio with av.open(..., metadata_errors="ignore"),
    an argument PyAV >= 14 removed (the .venv has av 19), so every file fails with
    a TypeError. transcribe/audio.py already writes 16 kHz mono 16-bit WAV with
    ffmpeg, so read those samples directly: faster-whisper's own decoder would
    resample to 16 kHz mono s16 and divide by 32768, giving the same array.
    Anything else still goes through the original decoder."""
    import wave

    import faster_whisper.transcribe as fwt
    import numpy as np

    if getattr(fwt.decode_audio, "_reads_wav", False):
        return
    original = fwt.decode_audio

    def decode_audio(input_file, sampling_rate=16000, split_stereo=False):
        if not split_stereo and isinstance(input_file, (str, Path)) \
                and str(input_file).lower().endswith(".wav"):
            with wave.open(str(input_file), "rb") as w:
                if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (sampling_rate, 1, 2):
                    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
                    return pcm.astype(np.float32) / 32768.0
        return original(input_file, sampling_rate=sampling_rate, split_stereo=split_stereo)

    decode_audio._reads_wav = True
    fwt.decode_audio = decode_audio


def _raise_real_transcribe_error(model, wav: Path, status: str) -> None:
    """transcribe/whisper.py swallows exceptions into a status string. Re-run the
    same call up to its first segment so the real traceback is visible, with the
    library versions that usually explain it."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    def v(pkg):
        try:
            return version(pkg)
        except PackageNotFoundError:
            return "missing"

    env = (f"python {platform.python_version()}, faster-whisper {v('faster-whisper')}, "
           f"ctranslate2 {v('ctranslate2')}, onnxruntime {v('onnxruntime')}, av {v('av')}")
    try:
        segments, _ = model.transcribe(str(wav), beam_size=5, vad_filter=True,
                                       vad_parameters={"min_silence_duration_ms": 500},
                                       word_timestamps=True)
        next(iter(segments), None)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"{status} — {env}. The working set is the one in "
                           "requirements.txt (run with the project's .venv).") from e
    raise RuntimeError(f"{status} — {env}; the first segment decoded fine on retry, "
                       "so the failure is later in the audio")


def get_record(url_or_id: str, mode: str = "auto", max_minutes: int | None = None,
               log=print) -> dict:
    """mode: 'stored' | 'live' | 'auto'.

    auto: the dataset transcript if the video was collected (the exact text the
    reported runs judged), else a transcript cached by an earlier live run,
    else download + transcribe now. live: always transcribe again.
    If a live attempt fails and a stored or cached transcript exists, it is used.
    """
    vid = video_id_from(url_or_id)
    stored = stored_record(vid) or cached_transcript(vid)
    if mode == "stored":
        if not stored:
            raise RuntimeError(f"{vid} is not in any collected dataset and has no cached "
                               "transcript; use live mode")
        return stored
    if mode == "auto" and stored:
        return stored
    try:
        return live_record(vid, max_minutes=max_minutes, log=log)
    except Exception as e:  # noqa: BLE001
        if stored:
            log(f"live transcription failed ({e}); using the stored transcript")
            return {**stored, "live_error": str(e)}
        raise


def window_times(segments: list[dict], n_words: int,
                 window: int, stride: int) -> list[tuple[float, float]] | None:
    """(start, end) seconds of each claim window from Whisper segments.

    Uses Whisper's word timestamps when they line up with the segment's
    whitespace tokens; otherwise spreads the words evenly over the segment.
    Mirrors the indexing of rag.pipeline.segment_claims.
    """
    if not segments:
        return None
    times: list[tuple[float, float]] = []
    for s in segments:
        words = s["text"].split()
        if not words:
            continue
        ww = s.get("words") or []
        if len(ww) == len(words):
            times += [(w["start"], w["end"]) for w in ww]
            continue
        step = (s["end"] - s["start"]) / len(words)
        times += [(s["start"] + i * step, s["start"] + (i + 1) * step)
                  for i in range(len(words))]
    if len(times) != n_words:      # transcript was edited or rebuilt: do not guess
        return None
    if n_words <= window:
        starts = [0]
    else:
        starts = list(range(0, max(1, n_words - window + stride), stride))
    return [(round(times[a][0], 1), round(times[min(a + window, n_words) - 1][1], 1))
            for a in starts]
