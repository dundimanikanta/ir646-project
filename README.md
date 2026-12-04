# IR646: reasoning-sentence filtering for retrieval

This project evaluates whether filtering an agent's reasoning improves retrieval with our
DR-Synth fine-tuned Qwen3-Embedding-0.6B retriever on BrowseComp-Plus.

Start with the [completed experiment index](experiments/README.md) for code, configurations,
results, and comparisons against Baseline 4.

For step-by-step execution, use the [instructor rerun guide](docs/INSTRUCTOR_RERUN.md).

## Experiment groups

| Experiment | Filter training | Completed evaluation |
|---|---|---|
| Original BCE settings | Original teacher-labelled BCE | Fixed 50% and cutoff 0.05; six agents |
| Document-contrastive settings | Document-contrastive MiniLM | Fixed 50% and cutoff 0.05; six agents |
| [3](experiments/experiment_3_context_filters/README.md) | Context BCE, pairwise, and hybrid | All three at 50%; Tongyi-DR and GPT-OSS, all 830 questions each |

The legacy `01`–`04` folders identify individual evaluation settings from the earlier runs.

## Execution entry points

| Stage | Actual computation | Notebook role |
|---|---|---|
| Baseline 4 retriever training, corpus indexing, raw replay | Python modules launched by code/modal_agentir.py | Optional controller |
| Original BCE classifier labeling | notebooks/IR_Final_Classifier_labeling.ipynb | Runs the labeling code |
| Original BCE classifier training | notebooks/IR_FInal_Classifier_training.ipynb | Runs the training code |
| Contrastive classifier training | notebooks/IR_Final_Contrastive_Classifier_Colab.ipynb | Runs the training code |
| Context classifier training (Experiment 3) | notebooks/IR_Final_Classifier_training_v2.ipynb | Runs training and records the supplied executed outputs |
| Filtering evaluation on BrowseComp-Plus | code/modal_filtering.py, code/modal_filtering_contrastive.py, or code/modal_filtering_context_v2.py | Optional launcher and report viewer |
| Experiment 3 submission | code/start_context_v2.py | Submits the detached pipeline and exits |

The completed filtering evaluations can run from terminal commands. Classifier
training runs in the corresponding Colab notebooks. The rerun guide connects their
checkpoint outputs to the evaluation workers.

## Project structure

~~~text
code/                         Shared baseline and filtering workers
notebooks/                    Labeling, training, and evaluation notebooks
experiments/
  01_bce_fixed_50/             Original filter, highest-scoring half
  02_bce_cutoff_0p05/          Original filter, cutoff 0.05
  03_contrastive_fixed_50/      New filter, highest-scoring half
  04_contrastive_cutoff_0p05/   New filter, cutoff 0.05
  experiment_3_context_filters/ Context BCE/pairwise/hybrid, two agents at 50%
  contrastive_training/        Executed training notebook and metrics
  comparison_by_agent.csv     All settings and deltas against Baseline 4
  comparison_mean.csv         Six-agent mean comparison
results/                      Original Baseline 4 result CSVs
model/                        Qwen adapter and classifier checkpoint locations
data/                         Input-data location notes
README.txt                    Detailed Baseline 4 reproduction instructions
~~~

Each numbered experiment uses the same layout:

~~~text
experiment.json               Model, policy, encoding, dataset coverage
run_report.json               Completed evaluation report
control_report.json           Passing keep-everything control
results/                      Summary, question-level metrics, baseline deltas
source/                       Exact evaluation worker and controller snapshot
README.md                     Method and file guide
~~~

## Completed results

Both sentence-selection rules were evaluated with the original BCE classifier and the new
document-contrastive classifier. Each run covered 127,600 recorded searches across six agents,
with 830 questions per agent. Values below are percentages averaged across the six agents.

| Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
|---|---:|---:|---:|---:|
| Baseline 4 | 25.769 | 33.643 | 29.716 | 67.445 |
| BCE filter: fixed 50% | 25.268 | 33.040 | 28.911 | 67.764 |
| BCE filter: cutoff 0.05 | 25.466 | 33.284 | 29.210 | 67.546 |
| Contrastive filter: fixed 50% | 24.080 | 31.608 | 27.500 | 67.704 |
| Contrastive filter: cutoff 0.05 | 21.448 | 28.464 | 24.461 | 66.842 |

The contrastive model's document-ranking gains did not transfer to improved sentence filtering
under these rules. The [experiment index](experiments/README.md) includes retention measurements
and interpretation. These are retrieval metrics, not answer-accuracy results.

### Experiment 3: context-aware filters

All three variants completed 46,739 searches and 1,660 question-agent rows for Tongyi-DR and
GPT-OSS-120B. The table below averages only these two agents; compare within this table.

| Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
|---|---:|---:|---:|---:|
| Baseline 4: same two agents | 24.234 | 31.705 | 28.127 | 61.717 |
| Context BCE, fixed 50% | 23.813 | 31.220 | 27.357 | 61.924 |
| Pairwise, fixed 50% | 23.683 | 31.036 | 27.307 | 61.882 |
| Hybrid, fixed 50% | 23.874 | 31.272 | 27.498 | 62.052 |

The filters retained 50.085% of sentence units. The first three metrics decreased relative to
Baseline 4; trajectory-union recall increased on average. See the
[complete per-agent results and rerun instructions](experiments/experiment_3_context_filters/README.md).

## Code and reproduction

- [Baseline 4 training and model use](README.txt): pinned sources, Modal commands, and Qwen adapter loading.
- [Original classifier labeling](notebooks/IR_Final_Classifier_labeling.ipynb) and
  [BCE training](notebooks/IR_FInal_Classifier_training.ipynb): supplied Colab notebooks with their original Drive paths.
- [Contrastive classifier training](notebooks/IR_Final_Contrastive_Classifier_Colab.ipynb):
  standalone Colab notebook with pilot/full modes.
- [Executed contrastive training run](experiments/contrastive_training/IR_Final_Contrastive_Classifier_full_run.ipynb):
  completed five-epoch run; selected checkpoint is epoch 1.
- [Executed context-filter training notebook](notebooks/IR_Final_Classifier_training_v2.ipynb):
  three separately trained context BCE, pairwise, and hybrid checkpoints.
- [BCE filtering controller](notebooks/IR_Final_Filtering_evaluation.ipynb) and
  [contrastive filtering controller](notebooks/IR_Final_Contrastive_Filtering_evaluation.ipynb):
  inspection, baseline control, sample, full replay, and download.

Filtering reuses the frozen Qwen retriever and document index. Sentence units keep their original
order, and the current search query is preserved. The original classifier uses 256-token pairs
with longest_first truncation; the contrastive classifier uses 512 tokens with only_second
truncation. The contrastive experiment changes training inputs as well as the loss.

In the local Modal launcher environment, install the filtering dependencies:

~~~bash
python -m pip install -r code/requirements-filtering.txt
~~~

Classifier checkpoints belong in [model/sentence_filter_l6/](model/sentence_filter_l6/README.txt)
and [model/sentence_filter_contrastive_l6/](model/sentence_filter_contrastive_l6/README.txt).
Experiment 3 uses [model/sentence_filter_context_v2/](model/sentence_filter_context_v2/README.md).
Large classifier weights, raw datasets, local runtime reports, and Modal caches are excluded
from Git. The saved Qwen LoRA adapter is included in model/final_adapter/.

Validate the committed result bundles locally:

~~~bash
python3 code/verify_published_experiments.py
python3 code/verify_context_v2_results.py
~~~
