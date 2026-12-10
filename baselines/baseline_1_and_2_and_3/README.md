# Baselines 1, 2, and 3: frozen BM25 and Qwen

This folder contains the standalone notebooks for the three frozen (untrained) baselines—two
query-only baselines (B1, B2) and the reasoning-plus-query baseline (B3):

| Baseline | Notebook | Retrieval input | Model and index |
| --- | --- | --- | --- |
| B1: `bm25_query` | [Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb](Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb) | Current recorded search query only | Pyserini `LuceneSearcher`, published BrowseComp-Plus Lucene index, k1=0.9, b=0.4 |
| B2: `qwen_query` | [Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb](Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb) | Same query with retrieval instruction | Frozen `Qwen/Qwen3-Embedding-0.6B`, published document vectors, exact normalized FAISS inner-product search |
| B3: `qwen_reasoning_query` | [Baselines_3.ipynb](Baselines_3.ipynb) | Current reasoning + current search query (`REASONING_PREFIX`) | Frozen `Qwen/Qwen3-Embedding-0.6B`, published document vectors, exact normalized FAISS inner-product search |

`Baselines_3.ipynb` also runs a separate `bm25_reasoning_query` comparison alongside B3.
Neither notebook trains a model, updates Qwen weights, calls Modal workers, or reruns agents.

---

## Baselines 1 and 2: query-only (`Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb`)

[Open the notebook](Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb) ·
[Run in Colab](https://colab.research.google.com/github/dundimanikanta/ir646-project/blob/main/baselines/baseline_1_and_2_and_3/Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb)

For B1 and B2, **no reasoning is appended**. Qwen uses last non-padding-token pooling,
1,024-dimensional L2-normalized vectors, a 2,048-token input limit, and query batch size eight.
Oversized queries raise an error; they are not silently truncated. Qwen revision:
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.

### Saved results (B1 and B2)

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

### Completion checks and exports (B1 and B2)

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

---

## Baseline 3: reasoning + query (`Baselines_3.ipynb`)

[Open the notebook](Baselines_3.ipynb) ·
[Run in Colab](https://colab.research.google.com/github/dundimanikanta/ir646-project/blob/main/baselines/baseline_1_and_2_and_3/Baselines_3.ipynb) ·
[Saved summary](../../results/summary_by_agent_3.csv)

### Configuration

`Baselines_3.ipynb` evaluates `RETRIEVERS = ["bm25_reasoning_query", "qwen_reasoning_query"]`
(where `qwen_reasoning_query` is Baseline 3) over the exact same 127,600 valid search steps,
830 questions per agent, six agents, and 100,195 documents:

* **Reasoning extraction & fallback:** `CONTENT_FALLBACK = True` reads the `model_call`
  reasoning field and falls back to the assistant turn's visible text when reasoning is empty
  (`23,705` steps for DS4 Pro and `2` for GPT-OSS-120B; `143` DS4 Pro steps remain empty).
* **Template & truncation:** Qwen prepends AgentIR's `REASONING_PREFIX` and formats inputs as
  `Instruct: ...\nQuery:Reasoning: <reasoning>\nQuery: <query>` with `MAX_INPUT_TOKENS = 2048`
  (clipping reasoning from its start while always preserving the full query; `5,221 / 127,600 = 4.1%`
  steps clipped, primarily GLM 5.1 at `14.1%` and Kimi K2.6 at `7.9%`). BM25 receives the same
  clipped reasoning plus query (`k1=0.9`, `b=0.4`, `LuceneSearcher` with clause-limit retry).
* **Model & search settings:** Frozen `Qwen/Qwen3-Embedding-0.6B` (revision
  `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`), published BrowseComp-Plus dense index
  (`Tevatron/browsecomp-plus-indexes`, revision `b3f37f70c33829eb09d04784a54277a31871fd63`),
  `QWEN_BATCH_SIZE = 8`, `SEARCH_BATCH_SIZE = 64`, `TOP_K = 10` (top 5 for recall, top 10 for nDCG).

### Saved results (B3)

Six-agent means in percentages, computed from [results/summary_by_agent_3.csv](../../results/summary_by_agent_3.csv)
(note that [the primary filtering analysis](../../experiments/README.md#averaging-and-confidence-intervals)
excludes DS4 Pro and averages the five remaining agents, giving `22.56%` Evidence R@5 for B3):

| Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 reasoning + query (`bm25_reasoning_query`) | 11.950 | 16.227 | 16.296 | 40.047 |
| B3: frozen Qwen reasoning + query (`qwen_reasoning_query`) | 22.382 | 29.426 | 26.075 | 62.381 |

### Completion checks and exports (B3)

* **Coverage & retrieval checks:** Step parsing must report `127,600` total valid search requests
  (`830` questions per agent). Retrieval must verify `127,600` hits for each active retriever in
  `RETRIEVERS` (`bm25_reasoning_query`, `qwen_reasoning_query`), and the final summary must contain
  `12` rows (`6` agents × `2` retrievers, each with `830` questions).
* **Export locations:** The final export cell writes:

```text
ROOT/runs/<run-id>/export/
  config.json, excluded_requests.json
  coverage.csv, step_inputs.csv
  step_metrics.csv, question_metrics.csv, summary_by_agent.csv
  comparison_with_query_only.csv
  bm25_reasoning_query.jsonl, qwen_reasoning_query.jsonl
ROOT/reports/reasoning_query_<run-id>.zip
```

---

## Shared Colab, local, and resume instructions

### Run in Colab

1. Open the Colab link for the notebook you want (`Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb`
   or `Baselines_3.ipynb`) and save a working copy.
2. Select a GPU runtime, such as T4. BM25 runs on CPU; CUDA accelerates Qwen query encoding.
3. Run cells in order. The setup cell installs Java 21 when needed and installs Python
   dependencies. Keep Colab's CUDA-enabled PyTorch. If prompted to restart the session,
   restart and rerun the setup cells.
4. In the configuration cell, keep `USE_GOOGLE_DRIVE=True` to mount your own Drive and
   preserve downloads and completed batches. Its default cache location is
   `/content/drive/MyDrive/COMPSCI646_Project/BrowseComp_Baselines`; change `ROOT` if needed.
   Set the flag to `False` for temporary `/content/browsecomp_baselines` storage.
5. Run data parsing, index preparation, retrieval, metrics, and export cells.
   There is no pilot selector: both notebooks evaluate all 830 questions and six agents.

The first run downloads the published Lucene index (approximately 2.17 GB), Qwen vectors,
model weights, and trajectories. Allow additional disk/RAM for the dense index, downloaded
sources, and saved rankings. No separately supplied classifier checkpoint or paid API key
is needed. Source revisions are pinned in each notebook. Some dependency ranges are broad,
so a fresh runtime is not an exact reconstruction of the historical environment.

### Run locally

Install Java 21 and a suitable PyTorch build before executing either notebook:

```bash
python3 -m venv .venv_baselines
source .venv_baselines/bin/activate
python -m pip install torch notebook
java -version
jupyter notebook baselines/baseline_1_and_2_and_3/Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb
# Or for Baseline 3:
jupyter notebook baselines/baseline_1_and_2_and_3/Baselines_3.ipynb
```

Confirm Java reports version 21, then run the notebook cells in order. Each notebook's
setup cell installs the remaining dependencies. Locally, Drive mounting is skipped and
`ROOT` defaults to `browsecomp_baselines` under the notebook working directory. CUDA is
used if available; otherwise Qwen runs on CPU and can be substantially slower. MPS is
not selected by either notebook. A fresh full local run has not been performed for this
publication.

### Resume and export format

Keep the source revisions, configuration, and `ROOT` unchanged to resume. Retrieval saves
atomic batch files under `ROOT/runs/<run-id>/<baseline>/`; completed matching batches are
reused. Changing package versions or configuration can change the run ID. Use a fresh
`ROOT` to recompute rather than reuse a completed cache. Avoid overlapping evaluations
writing to the same run directory.

The regenerated CSV metric columns use fractions. The notebooks display percentages;
the two small published B1/B2 CSVs in this directory also use percentages, explicitly named
`*_percent.csv` (while `results/summary_by_agent_3.csv` stores fractions). All four metrics
match the definitions in the [main evaluation documentation](../../docs/BASELINE4.txt). Keep
generated benchmark content and caches outside Git. In Colab, run `files.download(archive)`
to download the export ZIP, or retrieve it from your mounted Drive. Copying the archived
notebooks here changes their filenames/paths only; the model and retrieval code remain unchanged.
