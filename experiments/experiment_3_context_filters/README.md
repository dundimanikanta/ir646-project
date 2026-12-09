# Experiment 3: context-aware filters at 50% retention

All three filters completed evaluation across six agents: 830 questions per agent,
4,980 question-agent rows, and 127,600 recorded searches per filter. The six-agent results
combine the original Tongyi-DR/GPT-OSS run with the completed four-agent extension.
The extension finished on December 5, 2026, at 1:57 PM Eastern.

The table below gives full-run means across all six agents, including DS4 Pro.
DS4 Pro has no reasoning captured in the Baseline 4 replay, so it is excluded from
the [primary five-agent means](../comparison_mean.csv) and the separate
[paired-bootstrap interval results](../../results/paired_bootstrap_ci.csv).

Full-run mean scores across six agents, in percentages:

| Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
| --- | ---: | ---: | ---: | ---: |
| Baseline 4 | 25.769 | 33.643 | 29.716 | 67.445 |
| Context BCE | 25.257 | 33.006 | 28.940 | 67.609 |
| Pairwise | 25.010 | 32.727 | 28.696 | 67.733 |
| Hybrid | 25.268 | 33.022 | 28.992 | 67.697 |

In this full-run summary, all three filters reduced the first three metrics and increased
trajectory-union recall on average. The primary table uses equal-agent averaging;
the bootstrap pools valid agent/question differences. See
[averaging and confidence intervals](../README.md#averaging-and-confidence-intervals)
for this small weighting difference and the interval definitions.
DS4's recorded reasoning is empty. Its tiny, identical metric drift across the three
variants is consistent with subset-batch numerical ranking variation, rather than filtering.

## Files and method

```text
all_agents/                       Completed six-agent comparisons
  <variant>/results/              Question metrics and per-agent summaries
  <variant>/merge_report.json     Coverage and source-cohort identities
bce/, pairwise/, hybrid/          Original two-agent reports and training metadata
remaining_agents/                Four-agent reports, results, and extension source
source/                          Original evaluation worker and launcher
```

Use the [six-agent means](all_agents/comparison_mean.csv),
[per-agent comparison](all_agents/comparison_by_agent.csv), and
[extension completion report](remaining_agents/extension_pipeline.json).
The [extension record](../../docs/EXPERIMENT3_REMAINING_AGENTS.md) explains how the two
cohorts were combined and checked.

Training runs in the [v2 Colab notebook](../../notebooks/IR_Final_Classifier_training_v2.ipynb).
Evaluation runs in [modal_filtering_context_v2.py](../../code/modal_filtering_context_v2.py).
The three MiniLM-L6 classifiers use the original teacher-generated sentence labels:
soft-target BCE, within-turn pairwise ranking, and hybrid ranking/BCE. This experiment
does not use the seven negative documents to retrain these filters.

Each sentence is scored using its search query, original previous sentence, and position,
with a 384-token pair limit. For nonempty reasoning, the policy retains
`max(1, round(n * 0.5))` highest-scoring sentences in original order. The search query is
preserved. Retrieval uses the frozen Baseline 4 fine-tuned Qwen and the same
100,195-document index. The metrics measure offline retrieval on recorded trajectories.

## Setup and rerun all six agents

From the repository root, follow the environment and Baseline 4 preparation in the
[instructor guide](../../docs/INSTRUCTOR_RERUN.md). Use a clean checkout so the historical
baseline source hashes match. Supply the three trained checkpoint folders as described in
the [checkpoint README](../../model/sentence_filter_context_v2/README.md):

```text
model/sentence_filter_context_v2/{bce,pairwise,hybrid}/
  config.json
  model.safetensors
  tokenizer.json
  tokenizer_config.json
  filter_config.json
```

The files are supplied separately by the team. Their SHA256 values and training settings
are recorded in each original variant's `experiment.json` and `training_metrics.json`.
Check the supplied weights before starting:

```bash
python3 code/verify_context_v2_results.py --check-weights
```

Install `code/requirements-filtering.txt`, authenticate to your own Modal account, and use
the prepared `ir646-agentir` volume in that account/environment. A volume with the same name
in another account does not share the team's artifacts. If the active evaluator has changed,
restore the archived worker into `code/` in a disposable checkout before launching:

```bash
cp experiments/experiment_3_context_filters/source/modal_filtering_context_v2.py \
  code/modal_filtering_context_v2.py
python code/start_context_v2.py \
  --variant all --keep-percent 50 --seconds 3600 \
  --agents tongyi-dr,gpt-oss-120b-high,qwen35-35b-a3b,ds4pro,kimi26,glm51 \
  --run-id 10200950ca96b1ec4d6b
```

This reruns the six-agent experiment as one cohort. The published comparison was assembled
from two completed cohorts, so tiny numerical differences from batch grouping are possible.
The launcher uses the currently selected Modal profile/environment. It submits a detached
coordinator, prints the app/function-call IDs and receipt path, then exits. The laptop can
disconnect after successful submission.

The coordinator runs inspection, the keep-everything baseline control, and a filtered sample
for each variant before its complete evaluation. A failed control stops the pipeline.
Full invocations resume saved batches until completion; `--seconds` limits an invocation,
not total coverage. Do not launch overlapping calls for the same cohort and policy.
To evaluate one filter, replace `--variant all` with `bce`, `pairwise`, or `hybrid`.

## Check completion and download

Inspect the submitted app logs in Modal. The coordinator prints `volume_report`; download
that JSON from `ir646-agentir` using the path from this new run:

```bash
PIPELINE_PATH="/agentir/.../context_v2_pipeline.json"  # value printed by your run
mkdir -p reproduced_results/experiment_3
python -m modal volume get ir646-agentir "$PIPELINE_PATH" \
  reproduced_results/experiment_3/pipeline_report.json
```

Require `status: complete` and `stage: all_complete`. For each variant, require
`searches_checked: 127600`, six summary rows with 830 questions each, and a passing control.
Read its result directory from the newly downloaded pipeline report:

```bash
VARIANT="bce"  # pairwise or hybrid
REMOTE_DIR=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["variants"][sys.argv[2]]["full"]["volume_results_dir"])' \
  reproduced_results/experiment_3/pipeline_report.json "$VARIANT")
OUT="reproduced_results/experiment_3/$VARIANT"
mkdir -p "$OUT"
for NAME in summary_by_agent.csv question_metrics.csv comparison_by_agent.csv complete.json; do
  python -m modal volume get ir646-agentir "$REMOTE_DIR/$NAME" "$OUT/$NAME"
done
```

Repeat for all three variants. Compare question coverage and metrics with
`all_agents/<variant>/results/`. Question and summary CSVs use fractions; combined comparison
tables use percentages and percentage-point deltas. Use a fresh prepared Modal environment
to recompute results instead of returning an existing completed cache.

## Retrain the classifiers

Produce `clf_train.jsonl` and `clf_dev.jsonl` with the
[original labeling notebook](../../notebooks/IR_Final_Classifier_labeling.ipynb), or obtain
the team's supplied label files with combined label hash `6d8110b4875a`. Open the v2
training notebook in Colab with a GPU, install `transformers`, `huggingface_hub`, `scipy`,
`pandas`, and `tqdm` before its imports, and keep Colab's CUDA-enabled Torch. Set `DATA_DIR`
to the label folder and run the three ablation cells. Place the resulting checkpoints in
the directories above before evaluation.

The complete historical training environment was not captured; fresh training can produce
different weights. Exact evaluation reproduction uses the supplied checkpoints. Their
loading was checked in the fixed evaluation image with Torch 2.7.1 and Transformers 4.53.2.

## Original two-agent archive

The December 3 run evaluated Tongyi-DR and GPT-OSS-120B: 46,739 searches and 1,660 rows per
filter. Those files remain unchanged in the original variant directories, alongside the
[pipeline report](pipeline_report.json) and [two-agent comparison](comparison_mean.csv).
Its means are:

| Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
| --- | ---: | ---: | ---: | ---: |
| Baseline 4: two agents | 24.234 | 31.705 | 28.127 | 61.717 |
| Context BCE | 23.813 | 31.220 | 27.357 | 61.924 |
| Pairwise | 23.683 | 31.036 | 27.307 | 61.882 |
| Hybrid | 23.874 | 31.272 | 27.498 | 62.052 |

Run `python3 code/verify_context_v2_results.py` to check this historical two-agent archive
without a GPU or Modal account. The remaining four agents contributed another 80,861
searches and 3,320 rows per filter; the six-agent tables above include both cohorts.
