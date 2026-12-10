"""Window table, the evidence veto, and metrics on the false-positive windows.

Window ground truth comes from the hand label of the video:
  - NOT-fake video: every window is negative, so every flag is a false positive.
  - fake video: windows holding the annotated phrase are positive; flags
    elsewhere are "off-claim" (they may or may not be wrong — reported apart,
    as in experiments/window_metrics.py).
  - no label: window truth is unknown; only arm-level figures are shown.
"""
from __future__ import annotations

import re
import statistics

from rag.pipeline import overlap_veto, segment_claims

FLAG = {"FAKE_NEWS", "FAKE_NEWS_WEB"}
CLEAR = {"NOT_FAKE_NEWS", "NOT_FAKE_NEWS_WEB"}
ABSTAIN = {"NO_EVIDENCE", "UNVERIFIABLE"}

PREDICTORS = ("parametric", "evidence", "verifier", "veto")
PREDICTOR_NAMES = {
    "parametric": "Parametric arm",
    "evidence": "Evidence arm (RAG)",
    "verifier": "Verifier (both flag)",
    "veto": "Evidence veto",
}

FATES = {
    "NOT_FAKE_NEWS": "cleared by corpus",
    "NOT_FAKE_NEWS_WEB": "cleared by web",
    "FAKE_NEWS": "confirmed by corpus",
    "FAKE_NEWS_WEB": "confirmed by web",
    "NO_EVIDENCE": "evidence abstained (flag kept)",
    "ERROR": "evidence error (flag kept)",
}


# --- window ground truth ----------------------------------------------------

def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("'", "")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def positive_windows(transcript: str, phrase: str) -> list[int]:
    """1-based windows holding a whole segment of the annotated phrase.
    Same rule as experiments/window_metrics.positive_windows."""
    segs = [_norm(s) for s in re.split(r"\.\.\.|…", phrase or "")]
    segs = [s for s in segs if s]
    if not segs:
        return []
    wins = [_norm(w) for w in segment_claims(transcript)]
    return [i + 1 for i, w in enumerate(wins) if any(s in w for s in segs)]


def window_truth(n_windows: int, transcript: str, gold: dict | None) -> list[str]:
    """Per window: 'neg', 'pos', 'off' (fake video, away from the claim) or 'unk'."""
    if not gold or gold.get("label_fake_news") is None:
        return ["unk"] * n_windows
    wl = gold.get("window_labels")
    if wl:
        # Explicit per-window labels (demo/labels.json): listed windows are pos /
        # neg, the rest uncertain ('off', kept out of the FP counts). They are tied
        # to one segmentation, so a different window count means they do not apply.
        if wl.get("n_windows") != n_windows:
            return ["unk"] * n_windows
        pos, neg = set(wl.get("pos", [])), set(wl.get("neg", []))
        return ["pos" if n in pos else "neg" if n in neg else "off"
                for n in range(1, n_windows + 1)]
    if not gold["label_fake_news"]:
        return ["neg"] * n_windows
    pos = set(positive_windows(transcript, gold.get("flagged_phrase", "")))
    if not pos:
        return ["unk"] * n_windows
    return ["pos" if n in pos else "off" for n in range(1, n_windows + 1)]


# --- combining the arms -----------------------------------------------------

def build_table(parametric: list[dict], evidence: list[dict], transcript: str,
                gold: dict | None, overlap: bool = True,
                times: list[tuple[float, float]] | None = None) -> list[dict]:
    """One row per window with both verdicts and every predictor's decision."""
    if overlap:
        parametric, evidence = overlap_veto(parametric), overlap_veto(evidence)
    p = {r["window"]: r for r in parametric}
    e = {r["window"]: r for r in evidence}
    ns = sorted(set(p) | set(e))
    truth = window_truth(len(ns), transcript, gold)
    rows = []
    for i, n in enumerate(ns):
        pr, er = p.get(n, {}), e.get(n, {})
        pv, ev = pr.get("verdict", "ERROR"), er.get("verdict", "ERROR")
        p_flag, e_flag, e_clear = pv in FLAG, ev in FLAG, ev in CLEAR
        rows.append({
            "window": n,
            "start_s": times[i][0] if times and i < len(times) else None,
            "end_s": times[i][1] if times and i < len(times) else None,
            "text": pr.get("claim_text") or er.get("claim_text", ""),
            "truth": truth[i],
            "param_verdict": pv,
            "param_raw": pr.get("verdict_raw", pv),
            "param_stance": pr.get("stance", ""),
            "param_phrase": pr.get("flagged_phrase", ""),
            "param_reason": pr.get("reason", ""),
            "evid_verdict": ev,
            "evid_raw": er.get("verdict_raw", ev),
            "evid_addresses": er.get("addresses", ""),
            "evid_stance": er.get("stance", ""),
            "evid_phrase": er.get("flagged_phrase", ""),
            "evid_reason": er.get("reason", ""),
            "evid_origin": er.get("evidence_origin", ""),
            "evid_id": er.get("evidence_id", ""),
            "evid_text": er.get("debunk_text", ""),
            "evid_source": er.get("evidence_source", ""),
            "evid_url": er.get("evidence_url", ""),
            "evid_similarity": er.get("similarity"),
            "flag": {
                "parametric": p_flag,
                "evidence": e_flag,
                "verifier": p_flag and e_flag,
                "veto": p_flag and not e_clear,
            },
            "fate": FATES.get(ev, ev) if p_flag else "",
        })
    return rows


# --- metrics ----------------------------------------------------------------

def _rate(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def _kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def compute(rows: list[dict], gold: dict | None) -> dict:
    n = len(rows)
    neg = [r for r in rows if r["truth"] == "neg"]
    pos = [r for r in rows if r["truth"] == "pos"]
    off = [r for r in rows if r["truth"] == "off"]
    labelled_windows = bool(neg or pos)

    per = {}
    for k in PREDICTORS:
        flags = [r for r in rows if r["flag"][k]]
        fp = sum(r["flag"][k] for r in neg)
        tp = sum(r["flag"][k] for r in pos)
        video_pred = bool(flags)
        per[k] = {
            "flags": len(flags),
            "flag_rate": _rate(len(flags), n),
            "fp_windows": fp if labelled_windows else None,
            "tp_windows": tp if pos else None,
            "off_claim_flags": sum(r["flag"][k] for r in off) if off else None,
            "fpr_windows": _rate(fp, len(neg)),
            "specificity_windows": (round(1 - fp / len(neg), 3) if neg else None),
            "recall_windows": _rate(tp, len(pos)),
            "video_pred_fake": video_pred,
            "video_correct": (video_pred == gold["label_fake_news"]
                              if gold and gold.get("label_fake_news") is not None else None),
        }

    # The parametric flags that the evidence veto acts on.
    p_flags = [r for r in rows if r["flag"]["parametric"]]
    vetoed = [r for r in p_flags if not r["flag"]["veto"]]
    fp_rows = [r for r in p_flags if r["truth"] == "neg"]
    tp_rows = [r for r in p_flags if r["truth"] == "pos"]

    def fates(sub):
        out: dict[str, int] = {}
        for r in sub:
            out[r["fate"]] = out.get(r["fate"], 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def stances(sub):
        out: dict[str, int] = {}
        for r in sub:
            s = r["param_stance"] or "?"
            out[s] = out.get(s, 0) + 1
        return out

    fp_param = per["parametric"]["fp_windows"]
    fp_veto = per["veto"]["fp_windows"]
    tp_param = per["parametric"]["tp_windows"]
    tp_veto = per["veto"]["tp_windows"]
    vetoed_on_neg = sum(r["truth"] == "neg" for r in vetoed)
    vetoed_on_pos = sum(r["truth"] == "pos" for r in vetoed)

    fp_focus = {
        "fp_windows_parametric": fp_param,
        "fp_windows_veto": fp_veto,
        "fp_windows_removed": (fp_param - fp_veto) if fp_param is not None else None,
        "fp_reduction": _rate(fp_param - fp_veto, fp_param) if fp_param else None,
        "tp_windows_parametric": tp_param,
        "tp_windows_veto": tp_veto,
        "tp_retention": _rate(tp_veto, tp_param) if tp_param else None,
        "vetoes": len(vetoed),
        "veto_precision": _rate(vetoed_on_neg, vetoed_on_neg + vetoed_on_pos),
        "vetoes_off_claim": sum(r["truth"] == "off" for r in vetoed),
        "fp_fates": fates(fp_rows) if labelled_windows else None,
        "all_flag_fates": fates(p_flags),
        "fp_param_stance": stances(fp_rows) if fp_rows else None,
        "median_similarity_cleared": _median(
            [r["evid_similarity"] for r in p_flags if r["evid_verdict"] in CLEAR]),
        "median_similarity_kept": _median(
            [r["evid_similarity"] for r in p_flags if r["evid_verdict"] not in CLEAR]),
        "fp_windows_with_any_evidence": (sum(r["evid_verdict"] not in ABSTAIN | {"ERROR"}
                                             for r in fp_rows) if fp_rows else None),
    }

    ev = [r["evid_verdict"] for r in rows]
    arms = {
        "windows": n,
        "truth_counts": {t: sum(r["truth"] == t for r in rows)
                         for t in ("neg", "pos", "off", "unk") if any(r["truth"] == t for r in rows)},
        "param_verdicts": _count(r["param_verdict"] for r in rows),
        "evid_verdicts": _count(ev),
        "evid_abstention_rate": _rate(sum(v in ABSTAIN for v in ev), n),
        "evid_web_share": _rate(sum(r["evid_origin"] == "web" for r in rows), n),
        "errors": sum(r["param_verdict"] == "ERROR" for r in rows)
                  + sum(v == "ERROR" for v in ev),
        "flag_agreement": _rate(sum(r["flag"]["parametric"] == r["flag"]["evidence"]
                                    for r in rows), n),
        "flag_kappa": _kappa([r["flag"]["parametric"] for r in rows],
                             [r["flag"]["evidence"] for r in rows]),
        "overlap_veto_withdrawn": {
            "parametric": sum(r["param_raw"] in FLAG and r["param_verdict"] not in FLAG
                              for r in rows),
            "evidence": sum(r["evid_raw"] in FLAG and r["evid_verdict"] not in FLAG
                            for r in rows),
        },
    }
    return {"predictors": per, "fp_focus": fp_focus, "arms": arms,
            "gold": gold, "window_truth_available": labelled_windows}


def _count(it) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in it:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def agreement_with(rows: list[dict], reference: dict) -> dict | None:
    """Per-arm verdict agreement between this run and a stored run of the same video."""
    if not reference:
        return None
    out = {}
    for arm, key in (("parametric", "param_raw"), ("evidence", "evid_raw")):
        ref = {r["window"]: r["verdict"] for r in reference[arm]}
        same = [r for r in rows if r["window"] in ref]
        if not same:
            return None
        out[arm] = _rate(sum(r[key] == ref[r["window"]] for r in same), len(same))
    return out
