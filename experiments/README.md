# Completed filtering experiments

There are **nine full evaluation settings and six trained filter checkpoints**.
Each setting covers 4,980 unique agent/question rows: six agents × 830 questions,
with 127,600 recorded searches against the same 100,195-document corpus.
Baseline 4 is the additional unfiltered reference. Pilot and diagnostic runs are excluded.
DS4 Pro has no reasoning captured in the Baseline 4 replay. Primary means and paired
bootstrap intervals exclude DS4 Pro; per-agent result files retain all six agents.

| Report Experiment | Setting (Folder) | Filter checkpoint | Selection rule | Code and rerun instructions |
| --- | --- | --- | --- | --- |
| **Experiment 1** | [`01_bce_fixed_50/`](01_bce_fixed_50/) | Original BCE MiniLM | Top 50% | [Instructor guide](../docs/INSTRUCTOR_RERUN.md) |
| **Experiment 1** | [`02_bce_cutoff_0p05/`](02_bce_cutoff_0p05/) | Same original BCE | Score ≥ 0.05 | [Instructor guide](../docs/INSTRUCTOR_RERUN.md) |
| **Experiment 2** *(training)* | [`contrastive_training/`](contrastive_training/) | Document-contrastive MiniLM | Training record (no evaluation) | [Instructor guide](../docs/INSTRUCTOR_RERUN.md) |
| **Experiment 2** | [`03_contrastive_fixed_50/`](03_contrastive_fixed_50/) | Document-contrastive MiniLM | Top 50% | [Instructor guide](../docs/INSTRUCTOR_RERUN.md) |
| **Experiment 2** | [`04_contrastive_cutoff_0p05/`](04_contrastive_cutoff_0p05/) | Same document-contrastive | Score ≥ 0.05 | [Instructor guide](../docs/INSTRUCTOR_RERUN.md) |
| **Experiment 2** | [`05_contrastive_cutoff_30pct/`](05_contrastive_cutoff_30pct/) | Same document-contrastive | Score ≥ 0.00010229985472581486 | [Setting guide](05_contrastive_cutoff_30pct/README.md) |
| **Experiment 3** | [Context BCE](experiment_3_context_filters/all_agents/bce/results/) (`experiment_3_context_filters/`) | Context BCE | Top 50% | [Experiment 3 guide](experiment_3_context_filters/README.md) |
| **Experiment 3** | [Context pairwise](experiment_3_context_filters/all_agents/pairwise/results/) (`experiment_3_context_filters/`) | Context pairwise | Top 50% | [Experiment 3 guide](experiment_3_context_filters/README.md) |
| **Experiment 3** | [Context hybrid](experiment_3_context_filters/all_agents/hybrid/results/) (`experiment_3_context_filters/`) | Context hybrid | Top 50% | [Experiment 3 guide](experiment_3_context_filters/README.md) |
| **Experiment 4** | [`qwen_teacher_drop_stop/`](qwen_teacher_drop_stop/) | MiniLM DROP/DROP_PAIR/STOP | Learned deletion and STOP actions | [Full training and inference guide](../docs/LOOKAHEAD_FILTER_TRAINING.md) |

**Mapping folders to report Experiments 1–4:**
- **Experiment 1 (Original BCE):** `01_bce_fixed_50/` and `02_bce_cutoff_0p05/` (two evaluation settings from one BCE checkpoint).
- **Experiment 2 (Document-contrastive):** `contrastive_training/` (training record) plus `03_contrastive_fixed_50/`, `04_contrastive_cutoff_0p05/`, and `05_contrastive_cutoff_30pct/` (three evaluation settings from one contrastive checkpoint).
- **Experiment 3 (Context-aware):** `experiment_3_context_filters/` (contains all three variants—context BCE, pairwise, and hybrid—keeping the initial two-agent cohort, the disjoint four-agent extension, and combined `all_agents/` results).
- **Experiment 4 (Qwen-guided DROP/STOP):** `qwen_teacher_drop_stop/` (training and ninth evaluation setting).

The underlying directory names (`01_`–`05_`, `contrastive_training/`, `experiment_3_context_filters/`, and `qwen_teacher_drop_stop/`) are kept as-is because committed result manifests, bootstrap scripts, and verification checks refer to these exact paths.

The `01`–`05` names identify individual settings, rather than five separate training runs.
Experiment 3 preserves the original two-agent cohort and its disjoint four-agent extension;
`all_agents/` combines them. Original question rows are unchanged by merging.

[All per-agent scores and baseline deltas](comparison_by_agent.csv) ·
[Five-agent primary mean scores](comparison_mean.csv) · [Machine-readable index](index.json)

The [root README](../README.md#results) displays the complete comparison table.
Question and per-agent CSVs store fractions; combined comparisons store percentages
and percentage-point differences. Metrics measure retrieval on recorded trajectories.

## Averaging and confidence intervals

The primary mean table gives equal weight to five agents: Tongyi-DR, GPT-OSS-120B,
Qwen3.5-35B-A3B, Kimi K2.6 and GLM 5.1. For each metric, it first averages valid
question scores within each agent, then averages the five agent scores. DS4 Pro is
excluded because all 23,848 of its Baseline 4 replay inputs have empty reasoning.
All six agents remain in the saved per-question and per-agent result files; tables
explicitly labelled as six-agent full-run means retain their original scope.

[Paired 95% bootstrap intervals](../results/paired_bootstrap_ci.csv) report changes
from Baseline 4 in percentage points. The [script](../code/paired_bootstrap_ci.py)
uses 10,000 resamples with seed 646. It samples question IDs with replacement,
keeping the same question grouped across all five agents and preserving the
baseline/filter pairing. Within each resample it pools all valid agent/question
differences. These are individual percentile intervals, without adjustment for
multiple comparisons or variability from retraining.

The bootstrap's pooled statistic is not exactly the equal-agent statistic in
`comparison_mean.csv`: Tongyi-DR and Kimi K2.6 each have 829 scored questions for
the first three metrics, while the other agents have 830. Zero-search questions
are omitted for those metrics. The largest difference between the two point
estimates is approximately 0.000226 percentage points. Trajectory-union recall
includes all 830 questions for every agent, so its point estimates agree.
Report the interval results with their pooled definition; they are not exact
intervals for the equal-agent means. Confidence intervals for that statistic
would require applying equal-agent averaging within every bootstrap resample.

Run from the repository root to regenerate the interval CSV from saved question scores:

```bash
python3 code/paired_bootstrap_ci.py
```

This CPU-only calculation writes `results/paired_bootstrap_ci.csv`; it does not
retrain models or rerun retrieval.

## Findings and limits

All settings reduce the first three primary five-agent mean retrieval metrics relative
to Baseline 4. Trajectory-union changes vary. See
[averaging and confidence intervals](#averaging-and-confidence-intervals) before
interpreting the separate bootstrap results alongside the primary mean table.

The original BCE cutoff 0.05 retains 61.198% of sentence units; the same cutoff on the
document-contrastive model retains 8.696%. The adjusted cutoff retains 30.0817% overall.
It was calibrated on pooled unlabeled BrowseComp sentence scores for a compression budget,
not relevance judgments; this is not a fixed per-reasoning percentage or an independently
learned boundary. Model scores are not calibrated probabilities of usefulness.

The latest learned STOP policy retains 99.9758% of sentence units and gives essentially
the baseline results. Its teacher uses frozen fine-tuned Qwen, which previously saw
DR-Synth. MiniLM development questions are held out from student training only.

DS4's captured reasoning is empty. Its tiny, identical drift in the Experiment 3
four-agent extension reflects replay batching/numerical variation and must not be
attributed to filtering.

## Reproduce

Use the setting's guide above and obtain the files in [the artifact list](../docs/ARTIFACTS.md).
Training records are in [contrastive_training/](contrastive_training/), the original
classifier notebooks, and [qwen_teacher_drop_stop/](qwen_teacher_drop_stop/).
Large checkpoints, inputs, indexes and search caches are excluded from Git.

Validate the published bundles without downloading model weights or starting compute:

```bash
python3 code/verify_published_experiments.py
```
