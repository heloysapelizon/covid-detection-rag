# v1.0: version submitted with the thesis

This release is the exact code, data and results behind the thesis
*TITLE OF THE THESIS* (PUCRS, 2026). The thesis cites this tag. Later fixes
will be released as v1.1 and onward, and v1.0 will not change.

- Thesis PDF: *link once deposited*
- Archived copy: [10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX)

## What it is

A pipeline that collects YouTube videos about COVID-19 vaccines, transcribes
their audio, and flags claims that a curated evidence corpus contradicts. A
language model judges each claim against the retrieved passages. Results are
scored against hand-labelled videos that were never used for tuning.

| stage | package | role |
|---|---|---|
| Collection | `collect/` | YouTube Data API v3 search with neutral topic queries |
| Transcription | `transcribe/` | faster-whisper on the audio, English only, resumable |
| Fact-checking | `rag/` | windowed or whole-transcript adjudication against the corpus, with an optional web fallback |
| Evaluation | `experiments/` | the test/dev split, the experiment runner, scoring and every sweep |

## What is included

**Data**

- 119 test videos with usable transcripts, labelled by hand: 42 assert something false and 77 do not.
- Two development sets: 44 videos for tuning and 19 for testing the web fallback, with no overlap with the test set.
- An evidence corpus of 21 documents and 2,488 passages, each with a resolved DOI and a recorded licence.
- Window-level labels for the chunking, routing and prompt experiments.

**Results**, in `data/results/`, grouped by protocol:

| protocol | status | what it is |
|---|---|---|
| v1 | reported | 140-word windows. Each model has a parametric arm and an evidence arm. The arms are combined with the overlap veto and the evidence veto. |
| v2 | tested, not reported | v1 plus a time check. It scored worse than v1, so the files are kept only as a record. |
| v3 | reported as a comparison | One judgement per video over the whole transcript. |

Four models were evaluated: Gemma 4 12B and gpt-oss-20b served locally with
llama.cpp, and Qwen3.6-27B and gpt-oss-120b through OpenRouter.

Every result file records the model, every parameter, the output constraint,
the corpus size, the git commit and the run time. Any figure can therefore be
traced back to the configuration that produced it.

## Reproducing the results

No model has to be run. Every table in the thesis is recomputed from the
result files in the repository. The README section "Reproduzindo as tabelas"
maps each table to its script and input files. For example:

```bash
pip install -r requirements.txt
python experiments/datasets.py          # split sizes and leakage check
python experiments/score_verifier.py data/results/v1/test_run_openai-gpt-oss-120b_parametric.json \
                                     data/results/v1/test_run_openai-gpt-oss-120b_tavily.json --overlap-veto
python experiments/baselines.py         # reference classifiers
```

To rerun a model from scratch, see `scripts/run_test_model.sh` and the
"Uso" section of the README.

## Licensing

| content | licence |
|---|---|
| Code | MIT |
| Labels in `data/labels/` | CC BY 4.0 |
| Evidence passages | Each keeps the licence of its source document, listed in `data/evidence/sources.json`. Three are non-commercial. |
| Transcripts | Research use only. The spoken content belongs to the video creators. |
| Web-search pages | Not redistributed. Only the queries, URLs and retrieval times are kept. |

`LICENSE-DATA.md` gives the full terms. Creators can identify their videos by
video and channel id and ask for removal. `experiments/redact_text.py` strips
the transcript text from the result files and can restore it later.

## Known limitations

- The web fallback has no ground truth, so its verdicts are reported separately from the corpus figures.
- In v3, the Gemma 4 12B evidence arm was stopped before it finished. Only partial results are included.
- For Gemma 4 12B and gpt-oss-20b, the v1 combined-arm score file was not generated. Run `experiments/score_verifier.py` on their two v1 arms to produce it.
- Three retrieval parameters stay inert because the dev set did not have enough evidence to set them.
- The scripts in `scripts/workstation/` hard-code the paths of the GPU machine the runs used. They are kept as a record of how each run was launched.

## Citing

Use GitHub's "Cite this repository" button, or `CITATION.cff`. Please cite the
thesis together with the Zenodo DOI of this release.
