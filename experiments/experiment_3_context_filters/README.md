# Experiment 3: context-aware filters at 50% retention

Status: all three evaluations completed successfully. The app finished on December 3 at 5:49 PM Eastern.
See the [per-agent comparison](comparison_by_agent.csv), [two-agent means](comparison_mean.csv),
and [completed pipeline report](pipeline_report.json).
Cloud records: [resumed Modal app](https://modal.com/apps/manikantadundi/main/ap-tN2Fi1T2rtloTZRTxJEnLu)
and [launch receipt](launch.json).

This comparison covers Tongyi-DR and GPT-OSS-120B only. The legacy `01`–`04` folders
identify individual settings from the earlier original-BCE and document-contrastive runs.

| Setting | Value |
| --- | --- |
| Agents | `tongyi-dr`, `gpt-oss-120b-high` |
| Questions | All 830 per agent; 1,660 question-agent rows |
| Search calls per filter | 46,739: Tongyi 20,385; GPT-OSS 26,354 |
| Filters | Context BCE, pairwise, hybrid |
| Retention | Top 50% per nonempty reasoning, in original order |
| Retriever | Baseline 4 DR-Synth fine-tuned Qwen; same 100,195-document index |
| Input limits | MiniLM 384 tokens with original previous sentence/position; Qwen 8,192 tokens |
| Compute | Modal A100-80GB; fixed evaluation image and baseline source files |

Two-agent mean scores, in percentages:

| Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
| --- | ---: | ---: | ---: | ---: |
| Baseline 4 | 24.234 | 31.705 | 28.127 | 61.717 |
| Context BCE | 23.813 | 31.220 | 27.357 | 61.924 |
| Pairwise | 23.683 | 31.036 | 27.307 | 61.882 |
| Hybrid | 23.874 | 31.272 | 27.498 | 62.052 |

All three filters remain below Baseline 4 on the first three metrics. All improve GPT-OSS's
trajectory-union recall. These are descriptive results for two agents, not a six-agent mean
or a demonstrated statistically significant improvement.

Training computation is in [the v2 Colab notebook](../../notebooks/IR_Final_Classifier_training_v2.ipynb).
Evaluation computation is in [the Modal Python worker](../../code/modal_filtering_context_v2.py).
Use the five checkpoint files for each variant described in [the model README](../../model/sentence_filter_context_v2/README.md).
The selected checkpoints and training settings are recorded in each variant's
`experiment.json` and `training_metrics.json`. Download the checkpoint folders from the
team's Drive delivery; their exact SHA256 identities are in those experiment configurations.

For fresh classifier training, first produce `clf_train.jsonl` and `clf_dev.jsonl` with the
original labeling notebook, or use the team's supplied files with combined label hash
`6d8110b4875a`. Install `transformers`, `huggingface_hub`, `scipy`, `pandas`, and `tqdm` before
the v2 notebook's imports; keep Colab's CUDA-enabled Torch. Set `DATA_DIR` explicitly to the
intended `classifier_data` folder, then run the three ablation cells. The supplied model
configuration records Transformers 5.22.1, but the full historical package environment was
not captured. Fresh training may produce different weights; exact evaluation reproduction
uses the supplied, hash-verified checkpoints. Evaluation loading was checked with Torch 2.7.1
and Transformers 4.53.2 in the fixed Modal image.

The agent selection is part of every cache and report identity. Controls gather the exact
matching unfiltered Baseline 4 search results, including batches crossing original boundaries.
Metrics use only the selected agents and all their questions. The baseline comparison is
the same two rows of the original per-agent Baseline 4 results; no partial questions are sampled.

## Run

Use the setup and baseline preparation in [the instructor guide](../../docs/INSTRUCTOR_RERUN.md).
Run from a clean checkout whose six baseline source files match the historical manifest;
the active local experiment uses an isolated checkout to preserve other training edits.
Install `code/requirements-filtering.txt`, authenticate with `python -m modal setup`,
and supply all three checkpoint folders before launching. The archived worker in
`source/` is identical to `code/modal_filtering_context_v2.py`; copy it back into `code/`
if reproducing this run after changing the active worker. Do not run the snapshot directly
from `source/`, because the worker resolves model paths relative to its location.

```bash
python code/start_context_v2.py \
  --variant all --keep-percent 50 --seconds 3600 \
  --agents tongyi-dr,gpt-oss-120b-high \
  --run-id 10200950ca96b1ec4d6b
```

The coordinator completes inspection, raw control, and filtered sample for all three filters
before running their full two-agent evaluations sequentially. Each full invocation resumes
its saved batches, so time-limited slices continue automatically. Stop on a failed control.
Do not launch overlapping invocations of the same cohort and policy.
The [launcher](../../code/start_context_v2.py) submits a detached cloud call and exits;
it does not keep a local results wait open. Its receipt contains the app and function-call IDs.
Internet is needed for submission, status checks, and downloads; the laptop can disconnect
after successful submission. Results persist in the Modal volume and can be downloaded later.

For one filter, replace `--variant all` with `bce`, `pairwise`, or `hybrid`.
For individual stages, run `python -m modal run code/modal_filtering_context_v2.py`
with `--mode inspect`, `--mode sample --keep-percent 100`,
`--mode sample --keep-percent 50`, then `--mode full --keep-percent 50` with the same
`--agents` argument. Use 600-second samples and up to 3,600 seconds per full slice.

## Outputs

Each variant folder contains its configuration, control/sample/full reports, and result CSVs.
All three completed 46,739 checked searches and
1,660 question-agent rows, with two summary rows. The reported metrics are Evidence R@5,
Evidence nDCG@10, Gold R@5, and trajectory-union R@5; sentence retention is recorded too.

The worker prints the remote progress/result paths. Operational local files are under
`results/filtering/context_v2/cohort_<id>/<variant>/worker_<hash>/`.
The remote checkpoints persist if the local launcher disconnects.
The launch-and-exit helper does not automatically download final CSVs. After the progress
report says `all_complete`, use the printed `volume_results_dir` for each variant. For example,
the historical result path for a selected variant can be read from its saved run report:

```bash
VARIANT="bce"  # pairwise or hybrid
EXP="experiments/experiment_3_context_filters"
REMOTE_DIR=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["volume_results_dir"])' \
  "$EXP/$VARIANT/run_report.json")
OUT="reproduced_results/experiment_3/$VARIANT"
mkdir -p "$OUT"
for NAME in summary_by_agent.csv question_metrics.csv comparison_by_agent.csv complete.json; do
  python -m modal volume get ir646-agentir "$REMOTE_DIR/$NAME" "$OUT/$NAME"
done
```

Confirm that the newly printed result path and source/checkpoint identities match the saved
run report before using a historical path. New source or checkpoint bytes create a different
result path. An existing completed cache returns the saved results; use a fresh prepared Modal
environment from the instructor guide when independent recomputation is required.

Combined comparison CSVs use percentages and percentage-point deltas. Per-variant result
CSVs use fractions. Pairwise's final elapsed time covers only its resumed portion; it is
not the duration of the complete pairwise evaluation.

Validate the committed results without a GPU or Modal account:

```bash
python3 code/verify_context_v2_results.py
# Also validate the separately supplied checkpoint files:
python3 code/verify_context_v2_results.py --check-weights
```
