# Demo: one video, parametric arm vs evidence veto

From a YouTube link to the two arms side by side, the evidence veto, and metrics on
the false-positive windows. The prompts, retrieval, web fallback and window size
are the production code in `rag/` — the demo only adds concurrency and the report.

```
link ─► transcript ─► 140/70-word windows ─┬─► parametric arm (no evidence) ─┐
        (stored or                          └─► evidence arm (corpus → web) ──┴─► overlap veto ─► evidence veto ─► metrics
         yt-dlp + Whisper small)
```

## Run

```bash
source .venv/bin/activate                     # the project venv (Python 3.13), not conda base
pip install -r demo/requirements.txt          # + ffmpeg for live transcription
export OPENROUTER_API_KEY=...                 # TAVILY_API_KEY optional
python -m rag --build-index --no-extract      # once: must report 2488 passages

python -m demo https://www.youtube.com/watch?v=68QzzWGc4mI                  # live, Qwen3.6-27B
python -m demo https://www.youtube.com/watch?v=68QzzWGc4mI --engine replay  # the reported run, no API call
streamlit run demo/app.py                                                    # the UI
```

Defaults (`demo/settings.py`): OpenRouter, `qwen/qwen3.6-27b`, thinking off — the
reported Qwen configuration. Any env var overrides them.

| option | meaning |
|---|---|
| `--engine live` / `replay` | call the model now, or replay the verdicts of `data/results/v1/test_run_qwen-qwen3.6-27b_*_nothink.json` |
| `--transcript auto` / `stored` / `live` | `auto`: the dataset transcript if the video was collected, else the one cached by an earlier live run (`demo/cache/<id>_transcript.json`), else yt-dlp + faster-whisper (`small`, VAD, English only, ≤ 60 min — same settings as `transcribe/`); `live` always re-transcribes |
| `--web auto` | Tavily if `TAVILY_API_KEY` is set (as in the reported runs), else DuckDuckGo; `none` disables |
| `--no-overlap-veto` | score the raw arms (the reported figures apply the overlap veto to both) |
| `--label fake --claim "..."` | supply a label for a video that is not in the annotated sets |
| `--cached` | reuse `demo/cache/<id>_<engine>.json` |

Every run is cached in `demo/cache/`. **Warm the cache before presenting**: run the
live engine once on your machine, then `--cached` / "Reuse cached run" on the
hosted app. Hosted servers are often refused by YouTube, and a live run is
2 × (number of windows) model calls.

## A new video (not in any dataset)

```bash
brew install ffmpeg                                   # once
python -m demo "https://www.youtube.com/watch?v=<id>" --label fake --claim "<false phrase as spoken>"
```

The first run downloads the audio and transcribes the whole video (Whisper `small`
is fetched from Hugging Face the first time), then judges every window; later
runs reuse the saved transcript. Window timestamps come from Whisper's word
timings, so each flag links to its moment in the video. Without `--label` the
report shows what happened to each parametric flag (cleared / confirmed /
abstained) but cannot count false positives; the label can also be set
afterwards in the app's sidebar without calling the model again. For the
`--claim` phrase, copy the words from the transcript (`demo/cache/<id>_transcript.json`)
so they match a window.

## Metrics

Window truth comes from the hand label: in a not-fake video every window is
negative; in a fake video the windows holding the annotated phrase are positive
and the rest are *off-claim* (reported apart, since they may be right).

| metric | definition |
|---|---|
| FP windows (parametric → veto) | flagged negative windows before and after the veto |
| FP reduction | FP removed by the veto / parametric FP |
| window FPR, specificity | flagged / all negative windows, per predictor |
| claim-window recall, TP retention | annotated windows flagged; share of them the veto keeps |
| veto precision | vetoes that landed on negative windows / vetoes on labelled windows |
| fate of each parametric FP | cleared by corpus · cleared by web · confirmed · evidence abstained (flag kept) · error |
| stance on FP windows | parametric stance (asserting / neutral / denying) of the false flags |
| median similarity, cleared vs kept | retrieval score of the passage cited for vetoed vs surviving flags |
| abstention, web share, agreement, κ | evidence-arm `NO_EVIDENCE` rate, web-answered windows, flag agreement between arms |
| agreement with the reported run | live verdicts vs the stored v1 verdicts for the same windows (live engine only) |

Predictors: parametric, evidence arm alone, verifier (both flag the window),
evidence veto (parametric flag unless the evidence cleared that window) —
`docs/evidence-veto.md`. A video is fake when any window is flagged.

## Hosting

`streamlit run demo/app.py` from the repository root. Put the keys in the platform's
secrets (`demo/.streamlit/secrets.toml.example`). The embedding model and
faster-whisper need roughly 1.5 GB of RAM; a Hugging Face Space (CPU basic) fits,
Streamlit Community Cloud is tight. Add `ffmpeg` as a system package only if live
transcription is wanted. The live engine sends transcript text to OpenRouter.
