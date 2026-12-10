# Baselines 1, 2, and 3: frozen BM25 and Qwen

* **B1 & B2 (query-only):** [Open notebook](Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb) ·
  [Run in Colab](https://colab.research.google.com/github/dundimanikanta/ir646-project/blob/main/baselines/baseline_1_and_2_and_3/Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb)
* **B3 (reasoning + query):** [Open notebook](Baselines_3.ipynb) ·
  [Run in Colab](https://colab.research.google.com/github/dundimanikanta/ir646-project/blob/main/baselines/baseline_1_and_2_and_3/Baselines_3.ipynb) ·
  [Saved summary](../../results/summary_by_agent_3.csv)

Both notebooks are standalone and do not call the Modal training workers. `Baselines_3.ipynb` evaluates frozen `Qwen/Qwen3-Embedding-0.6B` (`qwen_reasoning_query`) and BM25 (`bm25_reasoning_query`) when the agent's current reasoning is prepended to the query (2,048-token cap, clipping reasoning from the start while preserving the full query; 5,221/127,600 steps clipped, with visible turn text fallback when `model_call` reasoning is empty). The query-only notebook contains B1 and B2:

| Baseline | Retrieval input | Model and index |
| --- | --- | --- |
| B1: `bm25_query` | Current recorded search query only | Pyserini `LuceneSearcher`, published BrowseComp-Plus Lucene index, k1=0.9, b=0.4 |
| B2: `qwen_query` | Same query with retrieval instruction | Frozen `Qwen/Qwen3-Embedding-0.6B`, published document vectors, exact normalized FAISS inner-product search |

No reasoning is appended, no model is trained, and agents are not run again. Qwen uses
last non-padding-token pooling, 1,024-dimensional L2-normalized vectors, a 2,048-token
input limit and query batch size eight. Oversized queries raise an error; they are not
silently truncated. Qwen revision:
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.

## Saved results

Both methods cover six agents, 830 questions per agent, and 127,600 valid searches per
method against 100,195 documents. Six-agent means, in percentages:

| Baseline | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
| --- | ---: | ---: | ---: | ---: |
| B1: query-only BM25 | 16.826 | 22.392 | 20.781 | 57.584 |
| B2: query-only frozen Qwen | 16.520 | 22.155 | 18.888 | 60.069 |

This baseline summary includes all six agents. The separate
[primary filtering analysis](../../experiments/README.md#averaging-and-confidence-intervals)
excludes DS4 Pro and uses five-agent means; the two aggregate populations differ.

[Per-agent results](results/summary_by_agent_percent.csv) ·
[Mean results](results/mean_by_baseline_percent.csv) · [Configuration](experiment.json)

These CSVs are extracted from the supplied notebook's saved display tables and retain
its three-decimal percentage precision. They are not full-precision raw exports.
The notebook is preserved unchanged; its execution counters are cleared, but its saved
coverage logs and outputs remain. Original ranked batches and per-question exports are
not included in this bundle. Rerunning the notebook regenerates them; adding the notebook
to this repository did not launch another evaluation.

## Run in Colab

1. Open the Colab link above and save a working copy.
2. Select a GPU runtime, such as T4. BM25 runs on CPU; CUDA accelerates Qwen query encoding.
3. Run cells in order. The setup cell installs Java 21 when needed and installs Python
   dependencies. Keep Colab's CUDA-enabled PyTorch. If prompted to restart the session,
   restart and rerun the setup cells.
4. In the configuration cell, keep `USE_GOOGLE_DRIVE=True` to mount your own Drive and
   preserve downloads and completed batches. Its default cache location is
   `/content/drive/MyDrive/COMPSCI646_Project/BrowseComp_Baselines`; change `ROOT` if needed.
   Set the flag to `False` for temporary `/content/browsecomp_baselines` storage.
5. Run data parsing, index preparation, query retrieval, metrics and export cells.
   There is no pilot selector: the notebook evaluates all 830 questions and six agents.

The first run downloads the published Lucene index (approximately 2.17 GB), Qwen vectors,
model weights and trajectories. Allow additional disk/RAM for the dense index, downloaded
sources and saved rankings. No separately supplied classifier checkpoint or paid API key
is needed. Source revisions are pinned in the notebook. Some dependency ranges are broad,
so a fresh runtime is not an exact reconstruction of the historical environment.

## Run locally

Install Java 21 and a suitable PyTorch build before executing the notebook:

```bash
python3 -m venv .venv_baselines
source .venv_baselines/bin/activate
python -m pip install torch notebook
java -version
jupyter notebook baselines/baseline_1_and_2_and_3/Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb
```

Confirm Java reports version 21, then run the notebook cells in order. The notebook's
setup cell installs the remaining dependencies. Locally, Drive mounting is skipped and
`ROOT` defaults to `browsecomp_baselines` under the notebook working directory. CUDA is
used if available; otherwise Qwen runs on CPU and can be substantially slower. MPS is
not selected by this notebook. A fresh full local run has not been performed for this
publication.

## Resume, completion and exported files

Keep the source revisions, configuration and `ROOT` unchanged to resume. Retrieval saves
atomic batch files under `ROOT/runs/<run-id>/<baseline>/`; completed matching batches are
reused. Changing package versions or configuration can change the run ID. Use a fresh
`ROOT` to recompute rather than reuse a completed cache. Avoid overlapping evaluations
writing to the same run directory.

The retrieval cell must print 127,600 results for **each** of `bm25_query` and `qwen_query`.
The metric summary must contain 12 rows: six agents for each baseline, all with 830 questions.
The export contains 9,960 question rows and 255,200 search-level metric rows across both
baselines. Its `config.json` records the actual source revisions and package versions.

The final export cell writes:

```text
ROOT/runs/<run-id>/export/
  config.json, excluded_requests.json
  coverage.csv, search_steps.csv
  step_metrics.csv, question_metrics.csv, summary_by_agent.csv
  bm25_query.jsonl, qwen_query.jsonl
ROOT/reports/query_only_<run-id>.zip
```

The regenerated CSV metric columns use fractions. The notebook displays percentages;
the two small published CSVs in this directory also use percentages, explicitly named
`*_percent.csv`. All four metrics match the definitions in the
[main evaluation documentation](../../docs/BASELINE4.txt). Keep generated benchmark
content and caches outside Git. In Colab, run `files.download(archive)` after the export
cell to download the ZIP, or retrieve it from your mounted Drive. Copying the archived
notebook here changes its filename only; the model and retrieval code remain unchanged.
