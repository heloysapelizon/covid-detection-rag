"""Streamlit demo: one YouTube video, parametric arm vs evidence veto.

    streamlit run demo/app.py

Keys come from the environment or .streamlit/secrets.toml:
OPENROUTER_API_KEY (required for the live engine), TAVILY_API_KEY (optional).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:  # hosted secrets -> environment, before rag reads it
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:  # noqa: BLE001 — no secrets file is fine
    pass

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402

from demo import settings  # noqa: E402,F401
from demo.core import analyse, cache_path, score  # noqa: E402
from demo.metrics import PREDICTOR_NAMES, PREDICTORS  # noqa: E402
from demo.source import video_id_from  # noqa: E402

DEFAULT_URL = "https://www.youtube.com/watch?v=68QzzWGc4mI"

# Status palette (dataviz reference): flag = critical, cleared = good,
# abstained = neutral, error = warning. Every cell also carries a glyph.
STATE_COLOR = {"flag": "#dc3c3d", "cleared": "#0aac23", "abstained": "#c2c2c2",
               "error": "#fbb315", "not flagged": "#e7e7e7"}
GLYPH = {"flag": "F", "cleared": "✓", "abstained": "–", "error": "!", "not flagged": ""}
TRUTH_GLYPH = {"neg": "−", "pos": "+", "off": "o", "unk": "?"}
TRUTH_NAME = {"neg": "negative (not-fake video)", "pos": "annotated false claim",
              "off": "off-claim or uncertain (not counted as FP)", "unk": "unknown"}

st.set_page_config(page_title="Fake-news detection demo", layout="wide")


def _state(verdict: str) -> str:
    if verdict in ("FAKE_NEWS", "FAKE_NEWS_WEB"):
        return "flag"
    if verdict in ("NOT_FAKE_NEWS", "NOT_FAKE_NEWS_WEB"):
        return "cleared"
    if verdict in ("NO_EVIDENCE", "UNVERIFIABLE"):
        return "abstained"
    return "error"


def _ts(s):
    return "" if s is None else f"{int(s // 60)}:{int(s % 60):02d}"


def _verdict_word(fake: bool) -> str:
    return "fake" if fake else "not fake"


# --- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("Input")
    url = st.text_input("YouTube link", DEFAULT_URL)
    engine = st.radio("Engine", ("live", "replay"), format_func={
        "live": f"Live — {os.environ['LLAMA_MODEL']} now",
        "replay": "Replay — verdicts of the reported test run"}.get)
    transcript_mode = st.selectbox(
        "Transcript", ("auto", "stored", "live"),
        help="auto: the dataset transcript when the video was collected, else one "
             "cached by an earlier live run, else yt-dlp + faster-whisper. "
             "live: always transcribe again", disabled=engine == "replay")
    web = st.selectbox("Web fallback", ("auto", "tavily", "duckduckgo", "none"),
                       help="auto = Tavily if TAVILY_API_KEY is set, else DuckDuckGo",
                       disabled=engine == "replay")
    max_minutes = st.number_input("Transcribe first N minutes (new videos)", 0, 60, 12,
                                  help="12 = the protocol cap the test set was transcribed with; "
                                       "0 = whole video (slow: Whisper runs on the CPU)",
                                  disabled=engine == "replay")
    workers = st.slider("Parallel model calls", 1, 12, 6, disabled=engine == "replay")
    use_cache = st.checkbox("Reuse cached run if present", value=True)
    st.header("Scoring")
    overlap = st.checkbox("Overlap veto on both arms (as reported)", value=True)
    label_mode = st.selectbox("Video label", ("stored", "fake", "not fake", "none"),
                              help="stored = the hand label, when the video was annotated")
    claim = st.text_area("Annotated false phrase (fake videos)", "",
                         disabled=label_mode != "fake",
                         help="Windows containing it are positives; '...' separates parts")
    run = st.button("Run", type="primary", width="stretch")

gold_override = None
if label_mode in ("fake", "not fake"):
    gold_override = {"label_fake_news": label_mode == "fake", "flagged_phrase": claim,
                     "split": "manual", "confidence": "user"}
elif label_mode == "none":
    gold_override = {"label_fake_news": None}

# --- run -------------------------------------------------------------------
if run:
    try:
        vid = video_id_from(url)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    bar = st.progress(0.0, text="starting…")
    log = st.empty()

    def progress(done, total, arm, n, verdict):
        bar.progress(done / total, text=f"{done}/{total} verdicts — {arm} window {n}: {verdict}")

    try:
        with st.spinner("Running…"):
            st.session_state["result"] = analyse(
                url, engine=engine, transcript_mode=transcript_mode, web=web,
                workers=workers, max_minutes=int(max_minutes), progress=progress, use_cache=use_cache,
                log=lambda msg: bar.progress(0.0, text=msg))
        bar.empty()
        log.empty()
    except Exception as e:  # noqa: BLE001
        bar.empty()
        st.error(f"{type(e).__name__}: {e}")
        if engine == "live" and cache_path(vid, "replay").exists():
            st.info("A replay of the reported run is cached for this video — switch the engine to Replay.")
        st.stop()

result = st.session_state.get("result")
if not result:
    st.title("Misinformation in YouTube transcripts")
    st.write("Paste a link and press **Run**. Each 140-word window is judged twice: by the model "
             "alone (parametric arm) and against retrieved evidence (evidence arm). The **evidence "
             "veto** keeps a parametric flag unless the evidence explicitly clears that window.")
    st.stop()

if label_mode == "none":
    scored = score(result, overlap=overlap, gold_override={})
else:
    scored = score(result, overlap=overlap, gold_override=gold_override)
rows, m = scored["rows"], scored["metrics"]
v, gold = result["video"], m["gold"]

# --- header ----------------------------------------------------------------
left, right = st.columns([2, 1])
with left:
    st.title(v.get("title") or v["video_id"])
    st.caption(f"{v.get('channel', '')} · {v.get('published_at', '')[:10]} · "
               f"{result['words']} words · {len(rows)} windows · transcript: "
               f"{v.get('transcript_source')} · model: {result['run'].get('model')} · "
               f"web: {result['run'].get('web_backend')} · {result['run']['engine']} "
               f"({result['run'].get('seconds', '?')} s)")
    if result["run"].get("errors"):
        st.warning(f"{result['run']['errors']} model call(s) failed (network or OpenRouter). "
                   "Those windows count as ERROR; the run was not cached — press Run again.",
                   title="Incomplete run")
    if v.get("live_error"):
        st.warning(f"Live transcription failed ({v['live_error']}); the stored transcript was used.")
    c = st.columns(4)
    has_gold = bool(gold) and gold.get("label_fake_news") is not None
    c[0].metric("Gold label", _verdict_word(gold["label_fake_news"]) if has_gold else "—",
                help=f"{gold.get('split')} set, confidence {gold.get('confidence')}" if has_gold else None)
    for col, k in ((c[1], "parametric"), (c[2], "veto")):
        p = m["predictors"][k]
        mark = "" if p["video_correct"] is None else ("✓ correct · " if p["video_correct"] else "✗ wrong · ")
        col.metric(PREDICTOR_NAMES[k], _verdict_word(p["video_pred_fake"]),
                   f"{mark}{p['flags']} flags", delta_color="off", delta_arrow="off")
    f = m["fp_focus"]
    if m["window_truth_available"]:
        c[3].metric("FP windows", f"{f['fp_windows_parametric']} → {f['fp_windows_veto']}",
                    f"{f['fp_windows_removed']} removed by the veto" if f["fp_windows_removed"] else "none removed",
                    delta_color="off", delta_arrow="off")
    else:
        c[3].metric("Vetoed flags", f"{f['vetoes']} of {m['predictors']['parametric']['flags']}",
                    "candidate false positives", delta_color="off")
with right:
    st.video(v.get("url") or f"https://www.youtube.com/watch?v={v['video_id']}",
             alt=f"YouTube video: {v.get('title') or v['video_id']}")

# --- window strip ----------------------------------------------------------
st.subheader("Window by window")
strip = []
for r in rows:
    base = {"window": r["window"], "time": _ts(r["start_s"]),
            "phrase": (r["param_phrase"] or r["evid_phrase"])[:120], "fate": r["fate"]}
    strip.append({**base, "row": "1 Parametric arm", "state": _state(r["param_verdict"]),
                  "verdict": r["param_verdict"], "reason": r["param_reason"][:200]})
    strip.append({**base, "row": "2 Evidence arm", "state": _state(r["evid_verdict"]),
                  "verdict": r["evid_verdict"], "reason": r["evid_reason"][:200]})
    strip.append({**base, "row": "3 Evidence veto",
                  "state": "flag" if r["flag"]["veto"] else
                           ("cleared" if r["flag"]["parametric"] else "not flagged"),
                  "verdict": "FLAG" if r["flag"]["veto"] else
                             ("vetoed" if r["flag"]["parametric"] else "—"),
                  "reason": r["fate"]})
sdf = pd.DataFrame(strip)
sdf["glyph"] = sdf["state"].map(GLYPH)
truth_df = pd.DataFrame([{"window": r["window"], "row": "0 Window truth",
                          "glyph": TRUTH_GLYPH[r["truth"]], "truth": TRUTH_NAME[r["truth"]]}
                         for r in rows])
order = ["0 Window truth", "1 Parametric arm", "2 Evidence arm", "3 Evidence veto"]
x = alt.X("window:O", title="window", axis=alt.Axis(labelAngle=0, labelOverlap=True))
y = alt.Y("row:N", sort=order, title=None, scale=alt.Scale(domain=order),
          axis=alt.Axis(labelExpr="slice(datum.label, 2)", labelOverlap=False))
cells = alt.Chart(sdf).mark_rect(cornerRadius=3, stroke="white", strokeWidth=2).encode(
    x=x, y=y,
    color=alt.Color("state:N", title="verdict",
                    scale=alt.Scale(domain=list(STATE_COLOR), range=list(STATE_COLOR.values())),
                    legend=alt.Legend(orient="top")),
    tooltip=["window", "time", "verdict", "fate", "phrase", "reason"])
text = alt.Chart(sdf).mark_text(fontSize=11, fontWeight="bold").encode(
    x=x, y=y, text="glyph:N",
    color=alt.condition("datum.state == 'flag' || datum.state == 'cleared'",
                        alt.value("#ffffff"), alt.value("#191919")))
truth = alt.Chart(truth_df).mark_text(fontSize=13, color="#666666").encode(
    x=x, y=y, text="glyph:N", tooltip=["window", "truth"])
st.altair_chart((cells + text + truth).properties(height=alt.Step(30)), width="stretch",
                alt=f"Verdict of each arm for {len(rows)} windows: parametric flags "
                    f"{m['predictors']['parametric']['flags']}, kept after the evidence veto "
                    f"{m['predictors']['veto']['flags']}")
st.caption("Truth row: − negative window · + annotated false claim · o off-claim or uncertain · "
           "? unknown. Glyphs: F flag · ✓ cleared · – abstained · ! error.")

# --- false-positive metrics -------------------------------------------------
st.subheader("False-positive windows")
a, b = st.columns([2, 3])
with a:
    if m["window_truth_available"]:
        tbl = pd.DataFrame([{
            "predictor": PREDICTOR_NAMES[k],
            "flags": m["predictors"][k]["flags"],
            "FP windows": m["predictors"][k]["fp_windows"],
            "window FPR": m["predictors"][k]["fpr_windows"],
            "specificity": m["predictors"][k]["specificity_windows"],
            "claim recall": m["predictors"][k]["recall_windows"],
            "video": _verdict_word(m["predictors"][k]["video_pred_fake"]),
        } for k in PREDICTORS])
        st.dataframe(tbl, hide_index=True, width="stretch",
                     alt="False-positive window metrics for each predictor")
        bits = [f"FP reduction **{f['fp_reduction']}**" if f["fp_reduction"] is not None else "",
                f"veto precision **{f['veto_precision']}**" if f["veto_precision"] is not None else "",
                f"TP retention **{f['tp_retention']}**" if f["tp_retention"] is not None else ""]
        st.markdown(" · ".join(b for b in bits if b) or "No parametric false positives on this video.")
    else:
        st.info("No window ground truth for this video — choose a label in the sidebar to score "
                "false positives. Shown: what happened to every parametric flag.")
    sim_c, sim_k = f["median_similarity_cleared"], f["median_similarity_kept"]
    st.caption(f"Median similarity of the cited passage: cleared flags {sim_c} · kept flags {sim_k}. "
               f"Evidence abstention {m['arms']['evid_abstention_rate']}, web share "
               f"{m['arms']['evid_web_share']}, flag agreement between arms "
               f"{m['arms']['flag_agreement']} (κ = {m['arms']['flag_kappa']}).")
    if m.get("reproduction"):
        st.caption(f"Verdict agreement with the reported run of this video: {m['reproduction']}")
with b:
    fates = f["fp_fates"] if m["window_truth_available"] else f["all_flag_fates"]
    if fates:
        fdf = pd.DataFrame([{"fate": k, "windows": c} for k, c in fates.items()])
        title = ("What the evidence arm did with each parametric false positive"
                 if m["window_truth_available"] else "What the evidence arm did with each parametric flag")
        bars = alt.Chart(fdf, title=title).mark_bar(
            cornerRadiusEnd=4, color="#257de0").encode(
            x=alt.X("windows:Q", title="windows", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("fate:N", sort="-x", title=None),
            tooltip=["fate", "windows"])
        labels = bars.mark_text(align="left", dx=4, color="#191919").encode(text="windows:Q")
        st.altair_chart((bars + labels).properties(height=alt.Step(40)), width="stretch",
                        alt=title + ": " + ", ".join(f"{k} {c}" for k, c in fates.items()))
    else:
        st.success("The parametric arm raised no false-positive window here.")

# --- each parametric flag ---------------------------------------------------
st.subheader("Each parametric flag and the evidence")
watch = (v.get("url") or f"https://www.youtube.com/watch?v={v['video_id']}")
for r in rows:
    if not r["flag"]["parametric"]:
        continue
    kept = r["flag"]["veto"]
    head = (f"Window {r['window']} {('· ' + _ts(r['start_s'])) if r['start_s'] is not None else ''} · "
            f"{'🔴 KEPT' if kept else '🟢 VETOED'} — {r['fate']} · truth: {TRUTH_NAME[r['truth']]}")
    with st.expander(head, expanded=not kept):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Parametric arm**")
            if r["param_phrase"]:
                st.markdown(f"> {r['param_phrase']}")
            st.write(r["param_reason"])
            if r["start_s"] is not None:
                st.markdown(f"[Jump to {_ts(r['start_s'])}]({watch}&t={int(r['start_s'])}s)")
        with c2:
            st.markdown(f"**Evidence arm — `{r['evid_verdict']}`** "
                        f"(addresses: {r['evid_addresses'] or '—'}, origin: {r['evid_origin'] or '—'})")
            st.write(r["evid_reason"])
            if r["evid_text"]:
                st.markdown(f"> {r['evid_text'][:600]}")
            if r["evid_source"]:
                src = f"[{r['evid_source']}]({r['evid_url']})" if r["evid_url"] else r["evid_source"]
                st.caption(f"{src} · similarity {r['evid_similarity']}")
        st.caption("Window text")
        st.text(r["text"])

# --- full table + export ----------------------------------------------------
with st.expander("All windows (table)"):
    st.dataframe(pd.DataFrame([{
        "window": r["window"], "time": _ts(r["start_s"]), "truth": r["truth"],
        "parametric": r["param_verdict"], "evidence": r["evid_verdict"],
        "veto": "FLAG" if r["flag"]["veto"] else "", "fate": r["fate"],
        "similarity": r["evid_similarity"], "text": r["text"],
    } for r in rows]), hide_index=True, width="stretch", alt="Every window with both verdicts and its text")

st.download_button("Download result + metrics (JSON)",
                   json.dumps({**result, **scored}, ensure_ascii=False, indent=1),
                   file_name=f"demo_{v['video_id']}_{result['run']['engine']}.json",
                   mime="application/json")
