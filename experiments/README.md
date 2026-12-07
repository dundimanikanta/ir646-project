# Completed filtering experiments

There are **nine full evaluation settings and six trained filter checkpoints**.
Each setting covers 4,980 unique agent/question rows: six agents × 830 questions,
with 127,600 recorded searches against the same 100,195-document corpus.
Baseline 4 is the additional unfiltered reference. Pilot and diagnostic runs are excluded.

| Setting | Filter checkpoint | Selection rule | Code and rerun instructions |
| --- | --- | --- | --- |
| [01](01_bce_fixed_50/) | Original BCE MiniLM | Top 50% | [Instructor guide](../docs/INSTRUCTOR_RERUN.md) |
| [02](02_bce_cutoff_0p05/) | Same original BCE | Score ≥ 0.05 | [Instructor guide](../docs/INSTRUCTOR_RERUN.md) |
| [03](03_contrastive_fixed_50/) | Document-contrastive MiniLM | Top 50% | [Instructor guide](../docs/INSTRUCTOR_RERUN.md) |
| [04](04_contrastive_cutoff_0p05/) | Same document-contrastive | Score ≥ 0.05 | [Instructor guide](../docs/INSTRUCTOR_RERUN.md) |
| [05](05_contrastive_cutoff_30pct/) | Same document-contrastive | Score ≥ 0.00010229985472581486 | [Setting guide](05_contrastive_cutoff_30pct/README.md) |
| [Experiment 3: BCE](experiment_3_context_filters/all_agents/bce/results/) | Context BCE | Top 50% | [Experiment 3 guide](experiment_3_context_filters/README.md) |
| [Experiment 3: pairwise](experiment_3_context_filters/all_agents/pairwise/results/) | Context pairwise | Top 50% | [Experiment 3 guide](experiment_3_context_filters/README.md) |
| [Experiment 3: hybrid](experiment_3_context_filters/all_agents/hybrid/results/) | Context hybrid | Top 50% | [Experiment 3 guide](experiment_3_context_filters/README.md) |
| [Qwen-teacher](qwen_teacher_drop_stop/) | MiniLM DROP/DROP_PAIR/STOP | Learned deletion and STOP actions | [Full training and inference guide](../docs/LOOKAHEAD_FILTER_TRAINING.md) |

**Folder names at a glance:** `01_`–`05_` are the five settings of the original BCE and
document-contrastive filters. `experiment_3_context_filters/` holds three settings (context
BCE, pairwise, hybrid). `qwen_teacher_drop_stop/` holds the ninth. `contrastive_training/`
is a training record, not an evaluation setting. The names are kept as-is because result
manifests and scripts refer to these paths.

The `01`–`05` names identify individual settings, rather than five separate training runs.
Experiment 3 preserves the original two-agent cohort and its disjoint four-agent extension;
`all_agents/` combines them. Original question rows are unchanged by merging.

[All per-agent scores and baseline deltas](comparison_by_agent.csv) ·
[Six-agent mean scores](comparison_mean.csv) · [Machine-readable index](index.json)

The [root README](../README.md#results) displays the complete comparison table.
Question and per-agent CSVs store fractions; combined comparisons store percentages
and percentage-point differences. Metrics measure retrieval on recorded trajectories.

## Findings and limits

All settings reduce the first three mean retrieval metrics relative to Baseline 4.
Trajectory-union changes vary. These are descriptive comparisons; statistical
significance has not been established.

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
