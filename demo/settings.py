"""Environment defaults for the demo. Import this BEFORE anything from `rag`.

`rag.config` reads the environment at import time, so the backend has to be
chosen first. Every default can be overridden by a real environment variable
(or, in the Streamlit app, by st.secrets).
"""
from __future__ import annotations

import os

DEFAULTS = {
    # Qwen3.6-27B through OpenRouter, thinking off — the reported configuration.
    "LLM_SERVER": "openrouter",
    "LLAMA_MODEL": "qwen/qwen3.6-27b",
    "LLM_REASONING": "off",
    # Failure logs go to data/results/demo/, never into the reported v1 folder.
    "RESULTS_VERSION": "demo",
    # rag defaults to 600 s per OpenRouter call (batch runs). A live demo must
    # fail fast instead: a normal call takes 2–5 s.
    "LLM_TIMEOUT_S": "60",
}

for _k, _v in DEFAULTS.items():
    os.environ.setdefault(_k, _v)

# The demo stores the raw verdicts of both arms and applies the overlap veto
# itself afterwards (it is a toggle in the report), so the pipeline must not.
os.environ["OVERLAP_VETO"] = "0"
os.environ["TIME_CHECK"] = "0"
