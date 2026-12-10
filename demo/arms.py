"""Run the two arms (parametric, evidence) on one transcript, or replay a stored run.

Each window is judged by the production functions of rag/pipeline.py, so the
demo uses exactly the prompts, retrieval and web fallback of the reported runs.
The only difference is concurrency: windows are independent, so they are sent
in parallel to keep a live demo to a few minutes.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from . import settings  # noqa: F401 — must precede the rag imports below

from rag import config as rag_config
from rag import llm as rag_llm
from rag.pipeline import check_transcript, check_transcript_parametric, segment_claims

ROOT = Path(__file__).resolve().parent.parent

# The batch runs retry a dropped connection 6 times, 20 s apart, which is right
# for an overnight run and wrong on stage: one network hiccup froze the demo for
# over an hour. Two quick retries, then the window is reported as ERROR.
rag_llm._RETRY_TRANSPORT = 2
rag_llm._RETRY_WAIT_S = 3


class _LockedIndex:
    """EvidenceIndex is not thread-safe (it keeps last_scope); serialise search."""

    def __init__(self, index):
        self._index = index
        self._lock = threading.Lock()

    def search(self, *args, **kwargs):
        with self._lock:
            return self._index.search(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._index, name)


@lru_cache(maxsize=1)
def load_index():
    from rag.index import EvidenceIndex
    index = EvidenceIndex.load()
    # Load the embedding model and the scope router now, once, instead of inside
    # the first parallel evidence call (that first load can take a minute when
    # the Hugging Face hub is slow).
    index.search("COVID-19 vaccine safety")
    return _LockedIndex(index)


def resolve_web(name: str) -> str:
    """'auto' = Tavily when a key is present (as in the reported runs), else DuckDuckGo."""
    if name != "auto":
        return name
    from rag.websearch import _api_key_from_env
    return "tavily" if _api_key_from_env("TAVILY_API_KEY") else "duckduckgo"


def run_live(transcript: str, published: str | None = None, web: str = "auto",
             workers: int = 4, progress=None) -> dict:
    """Judge every window with both arms. Returns {'parametric': [...], 'evidence': [...]}.

    progress(done, total, arm, window, verdict) is called after each verdict.
    """
    from rag.websearch import get_backend

    windows = segment_claims(transcript)
    index = load_index()
    web_name = resolve_web(web)
    backend = get_backend(web_name)

    def parametric(n: int, text: str) -> dict:
        r = check_transcript_parametric(text, published=published)[0]
        return {**r, "window": n, "claim_text": text}

    def evidence(n: int, text: str) -> dict:
        r = check_transcript(text, index, verbose=False, web_fetch_fn=backend,
                             published=published)[0]
        return {**r, "window": n, "claim_text": text}

    out = {"parametric": {}, "evidence": {}}
    total = 2 * len(windows)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {}
        for n, text in enumerate(windows, 1):
            futures[pool.submit(parametric, n, text)] = ("parametric", n)
            futures[pool.submit(evidence, n, text)] = ("evidence", n)
        for fut in as_completed(futures):
            arm, n = futures[fut]
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001 — one window must not kill the demo
                r = {"window": n, "claim_text": windows[n - 1], "verdict": "ERROR",
                     "reason": f"{type(e).__name__}: {str(e)[:200]}"}
            out[arm][n] = r
            done += 1
            if progress:
                progress(done, total, arm, n, r["verdict"])

    return {
        "parametric": [out["parametric"][n] for n in sorted(out["parametric"])],
        "evidence": [out["evidence"][n] for n in sorted(out["evidence"])],
        "run": {
            "source": "live",
            "model": rag_config.LLAMA_MODEL,
            "server": rag_config.LLAMA_URL,
            "reasoning": rag_config.LLM_REASONING or "default",
            "web_backend": web_name,
            "corpus_passages": len(index.passages),
            "window_words": rag_config.CLAIM_WINDOW_WORDS,
            "stride_words": rag_config.CLAIM_STRIDE_WORDS,
            "top_k": rag_config.TOP_K,
        },
    }


def stored_run_files(model: str | None = None, results_version: str = "v1") -> tuple[Path, Path]:
    """The reported parametric / evidence files for a model, e.g. Qwen no-think."""
    model = model or rag_config.LLAMA_MODEL
    slug = model.replace("/", "-").replace(":", "-")
    tag = rag_config.reasoning_tag()
    d = ROOT / "data" / "results" / results_version
    return (d / f"test_run_{slug}_parametric{tag}.json",
            d / f"test_run_{slug}_tavily{tag}.json")


def run_replay(video_id: str, model: str | None = None) -> dict | None:
    """The verdicts the reported test-set run produced for this video (no model call)."""
    par_path, evi_path = stored_run_files(model)
    if not (par_path.exists() and evi_path.exists()):
        return None
    par = json.loads(par_path.read_text(encoding="utf-8"))
    evi = json.loads(evi_path.read_text(encoding="utf-8"))
    if video_id not in par["videos"] or video_id not in evi["videos"]:
        return None
    meta = evi.get("run") or {}
    st = meta.get("settings") or {}
    return {
        "parametric": par["videos"][video_id]["results"],
        "evidence": evi["videos"][video_id]["results"],
        "run": {
            "source": f"replay of {par_path.name} + {evi_path.name}",
            "model": st.get("LLAMA_MODEL"),
            "server": st.get("LLAMA_URL"),
            "reasoning": rag_config.LLM_REASONING or "default",
            "web_backend": meta.get("web_backend"),
            "corpus_passages": meta.get("corpus_passages"),
            "git_commit": meta.get("git_commit"),
            "window_words": st.get("CLAIM_WINDOW_WORDS"),
            "stride_words": st.get("CLAIM_STRIDE_WORDS"),
            "top_k": st.get("TOP_K"),
        },
    }
