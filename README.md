# IR646: reasoning filtering for retrieval

We test whether removing reasoning sentences improves BrowseComp-Plus retrieval with
our DR-Synth fine-tuned Qwen3-Embedding-0.6B retriever (Baseline 4).

**Completed: nine full filtering evaluation settings using six filter checkpoints.**
Each setting covers six agents, all 830 questions per agent, and 127,600 recorded
searches. These are offline retrieval evaluations; agents' trajectories are replayed,
and final-answer accuracy is not measured.
DS4 Pro has no reasoning captured in the Baseline 4 replay, so the primary filtering means below exclude it;
per-agent results preserve all six agents.

## For graders: review in three steps

1. **Read the results** in the [table below](#results). The short answer: no filter
   improves the first three mean metrics over Baseline 4.
2. **Verify the committed numbers** in a few seconds. This needs only Python 3, with no
   GPU, Modal account or downloads:

   ```bash
   python3 code/verify_published_experiments.py
   ```

   It recomputes every setting's averages, baseline deltas and combined tables from the
   committed per-question CSVs, and checks the links in this README and the experiment guides.
3. **Inspect any setting** through the [experiment index](experiments/README.md), which
   links each result folder to the code and instructions that produced it. A guide to the
   scripts in `code/` is in [code/README.md](code/README.md).

Rerunning the GPU experiments is optional; see [Rerun the experiments](#rerun-the-experiments).

## Results

Primary percentages are averaged equally across the five agents with recorded reasoning;
DS4 Pro is excluded because filtering cannot change its empty reasoning input.
Paired bootstrap intervals use the same five-agent cohort but pool valid agent-question
differences within each question resample; their weighting therefore differs from the
equal-agent means. See [the intervals](results/paired_bootstrap_ci.csv).

| Experiment | Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline 4 | Unfiltered retriever | 26.874 | 34.954 | 31.092 | 66.932 |
| Experiment 1 | [Original BCE: fixed 50%](experiments/01_bce_fixed_50/) | 26.273 | 34.231 | 30.127 | 67.314 |
| Experiment 1 | [Original BCE: cutoff 0.05](experiments/02_bce_cutoff_0p05/) | 26.510 | 34.523 | 30.485 | 67.052 |
| Experiment 2 | [Document-contrastive: fixed 50%](experiments/03_contrastive_fixed_50/) | 24.848 | 32.512 | 28.433 | 67.242 |
| Experiment 2 | [Document-contrastive: cutoff 0.05](experiments/04_contrastive_cutoff_0p05/) | 21.688 | 28.739 | 24.787 | 66.208 |
| Experiment 2 | [Document-contrastive: pooled 30% cutoff](experiments/05_contrastive_cutoff_30pct/) | 24.140 | 31.648 | 27.384 | 67.038 |
| Experiment 3 | [Context BCE: fixed 50%](experiments/experiment_3_context_filters/all_agents/bce/) | 26.260 | 34.190 | 30.163 | 67.131 |
| Experiment 3 | [Context pairwise: fixed 50%](experiments/experiment_3_context_filters/all_agents/pairwise/) | 25.964 | 33.855 | 29.870 | 67.280 |
| Experiment 3 | [Context hybrid: fixed 50%](experiments/experiment_3_context_filters/all_agents/hybrid/) | 26.273 | 34.209 | 30.225 | 67.236 |
| Experiment 4 | [Qwen-teacher: learned DROP/STOP](experiments/qwen_teacher_drop_stop/) | 26.870 | 34.950 | 31.087 | 66.929 |

None improves the first three primary five-agent mean metrics over Baseline 4. The Qwen-teacher student
retains 99.9758% of sentence units, so its results essentially match the baseline.
See [the experiment index](experiments/README.md) for retention and validation limits.

[Paired bootstrap intervals](results/paired_bootstrap_ci.csv) report filter-minus-Baseline-4
changes in percentage points for the same five agents. Their calculation pools valid
agent/question differences, whereas the table above weights each agent equally.
Two agents have one zero-search question each, causing a small weighting difference;
these intervals therefore describe a slightly different aggregate statistic. See
[averaging and confidence intervals](experiments/README.md#averaging-and-confidence-intervals)
for the exact definitions and the [script](code/paired_bootstrap_ci.py).

## Start here

| Task | Instructions |
| --- | --- |
| See every completed setting, result and code entry point | [Experiment index](experiments/README.md) |
| Run Baselines 1, 2 and 3: frozen BM25 and Qwen | [Notebooks and rerun guide](baselines/baseline_1_and_2_and_3/README.md) |
| Browse baseline code and saved results | [Baseline index](baselines/README.md) |
| Find the script behind a step | [Code guide](code/README.md) |
| Map notebooks to Experiments 1--3 | [Notebooks guide](notebooks/README.md) |
| Rerun Experiment 1 (original BCE) or Experiment 2 (document-contrastive) | [Instructor guide](docs/INSTRUCTOR_RERUN.md) |
| Train or evaluate Experiment 3 (context-aware filters) | [Experiment 3 guide](experiments/experiment_3_context_filters/README.md) |
| Train or use Experiment 4 (Qwen-teacher DROP/STOP filter) | [Full training and inference guide](docs/LOOKAHEAD_FILTER_TRAINING.md) |
| Obtain weights and large input files | [Artifact delivery and placement](docs/ARTIFACTS.md) |
| Train or use the Baseline 4 retriever | [Baseline 4 guide](docs/BASELINE4.txt) |

### Run Baselines 1 and 2

Open the [query-only baseline notebook in Colab](https://colab.research.google.com/github/dundimanikanta/ir646-project/blob/main/baselines/baseline_1_and_2_and_3/Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb),
select a T4 GPU, and run the cells in order. The setup cell installs Java 21 and the
remaining dependencies; keep Colab's CUDA-enabled PyTorch. Mount your own Drive when
prompted to persist downloads and saved batches. The notebook downloads the published
indexes and evaluates all six agents and 830 questions without training a model.
Expect 127,600 searches per baseline and 12 per-agent summary rows. The final cell
exports result CSVs and rankings. See the [complete rerun guide](baselines/baseline_1_and_2_and_3/README.md)
for local setup, paths, resume behavior, saved results, and [Baselines_3.ipynb](baselines/baseline_1_and_2_and_3/Baselines_3.ipynb)
for Baseline 3 (`qwen_reasoning_query`).

## Structure

```text
code/                          Runnable Python launchers, workers and verification
  filtering/                   Qwen-teacher policy, training and inference helpers
baselines/                     Baseline index; standalone B1--B3 notebooks, results and guide
notebooks/                     Original labeling and classifier-training notebooks
experiments/
  01_bce_fixed_50/              Experiment 1: Original BCE, top 50%
  02_bce_cutoff_0p05/           Experiment 1: Original BCE, score >= 0.05
  03_contrastive_fixed_50/      Experiment 2: Document-contrastive, top 50%
  04_contrastive_cutoff_0p05/   Experiment 2: Document-contrastive, score >= 0.05
  05_contrastive_cutoff_30pct/  Experiment 2: Document-contrastive, ~30% pooled cutoff
  contrastive_training/         Experiment 2: Executed training record
  experiment_3_context_filters/ Experiment 3: Context BCE, pairwise and hybrid (all six agents)
  qwen_teacher_drop_stop/       Experiment 4: Full Qwen-teacher training and learned STOP evaluation
  comparison_by_agent.csv       All nine settings and Baseline 4
  comparison_mean.csv           Five-agent primary means (DS4 Pro excluded)
docs/                          Setup, rerun and artifact instructions; Baseline 4 guide
model/                         Included Qwen adapter; supplied filter locations
data/                          Supplied input locations; large files excluded from Git
results/                       Original Baseline 4 result CSVs
```

**Why Baseline 4 stays in `code/`:** its retriever, data-loading, indexing and evaluation
modules are shared by the filtering experiments. Baselines 1--3 use standalone
notebooks under `baselines/`. The [baseline index](baselines/README.md) links to Baseline 4's
[guide](docs/BASELINE4.txt), [implementation](code/modal_agentir.py) and
[results](results/summary_by_agent.csv), so all baselines can be found from one place
without duplicating or moving shared modules.

Experiment folders contain configurations, completion reports and result CSVs. Code
shared between experiments stays in `code/`; historical workers are preserved where
their exact version is needed. The Qwen-teacher manifest records its executed modules.

## What executes the training and evaluation?

| Stage | Actual computation |
| --- | --- |
| Baselines 1 and 2 retrieval and evaluation | `baselines/baseline_1_and_2_and_3/Baseline_1_and_2_Query_Only_BM25_and_Qwen.ipynb` |
| Baseline 3 retrieval and evaluation | `baselines/baseline_1_and_2_and_3/Baselines_3.ipynb` |
| Baseline 4 retriever training and replay | `code/modal_agentir.py` and `agentir_*.py` |
| Experiment 1 labels and training | Labeling and BCE training notebooks in [`notebooks/`](notebooks/README.md) |
| Experiment 2 filter training | `notebooks/IR_Final_Contrastive_Classifier_Colab.ipynb` |
| Experiment 3 filter training | `notebooks/IR_Final_Classifier_training_v2.ipynb` |
| Earlier filtering evaluations (Experiments 1–3) | Matching `code/modal_filtering*.py` worker |
| Experiment 4 targets, student training and evaluation | `code/start_full_filter.py` launches `code/modal_full_lookahead_filter.py` |

The notebooks contain the earlier classifiers' training code. Evaluation runs in
Python workers on Modal. The latest Qwen-teacher experiment also trains in Python;
it does not execute a notebook. Detached launches continue after laptop disconnection.

## Rerun the experiments

Get the repository:

```bash
git clone https://github.com/dundimanikanta/ir646-project.git
cd ir646-project
```

For remote computation, use Python 3.11 and your own Modal account:

```bash
python3.11 -m venv .venv_modal
source .venv_modal/bin/activate
python -m pip install -r code/requirements-filtering.txt
python -m modal setup
```

Then follow the matching guide in [Start here](#start-here). Each guide states required files, checkpoint
locations, launch commands, completion checks and result downloads. Large weights,
datasets and indexes are delivered separately through the [team's Drive folder](https://drive.google.com/drive/folders/1OcFxFWMYAmdg7ZDeZk28teSJL_Rl_UuO).
**All six ZIPs are uploaded; their names and file sizes have been verified.** [ARTIFACTS.md](docs/ARTIFACTS.md) lists the prepared weight and data deliveries,
their checksums and placement. The Qwen LoRA adapter is included in Git. The public
pretrained Qwen base weights are downloaded at the pinned revision during setup.

## AI Assistance Disclosure

AI tools assisted with repository documentation, file organization, and reviewing and verifying code during experimentation. The team remains responsible for the code, reported results, and conclusions.
