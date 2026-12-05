# Contrastive filter: approximately 30% pooled sentence retention

Completed: **127,600 searches, six agents, 830 questions per agent**, with 4,980
question-agent result rows. This reuses the document-contrastive MiniLM checkpoint from
[the earlier contrastive settings](../03_contrastive_fixed_50/README.md); no new training
was performed.

The retained sentences have sigmoid(raw model logit) **≥ 0.00010229985472581486**
(raw logit ≥ -9.1875). The cutoff was selected from pooled **unlabeled BrowseComp-Plus
sentence scores** to retain at least 30% of all sentence units, including every tied
score at the boundary. It was not selected using relevance labels or retrieval results.
This is a compression-budget calibration on the evaluation inputs, rather than an
independently learned relevance boundary.

Measured retention was **1,111,830 / 3,696,034 = 30.0817%**. The fraction varies by
reasoning and agent; it is not a requirement to keep 30% in every reasoning. There were
2,116 previously nonempty reasoning passages made empty. The search query is preserved,
and retained units keep their original order. See [policy_selection.json](policy_selection.json)
and [per-agent retention](results/retention_by_agent.json).

## Rerun

Use the setup, exact classifier checks, and baseline preparation in the
[instructor rerun guide](../../docs/INSTRUCTOR_RERUN.md). In a disposable checkout with
the required original contrastive checkpoint and completed baseline inputs, select:

```bash
EXPERIMENT="05_contrastive_cutoff_30pct"
WORKER="modal_filtering_contrastive.py"
POLICY=(--keep-percent 100 --score-threshold 0.00010229985472581486)
```

Then follow the guide's worker restoration, inspection, keep-everything control,
policy sample, full evaluation, and result-download steps with those variables.
The archived worker in [source/](source/) is the exact version used; restore it to
`code/modal_filtering_contrastive.py` before executing it. The controller notebook is
the historical shared controller; supply this setting's explicit cutoff when using it.
Require `status: complete` and `searches_checked: 127600`. All six agent summaries must
contain 830 questions each. Internet is needed for submission and downloads; detached
Modal computation continues after the laptop disconnects.

To inspect how the historical cutoff was selected, see [policy_selection.json](policy_selection.json).
The exact value above repeats the published policy without requiring its score-calibration
step. Classifier weights and baseline data are supplied separately as described in the guide.

## Files

- [experiment.json](experiment.json): model identity, policy, calibration method, coverage,
  and exact worker hash.
- [run_report.json](run_report.json): completed full evaluation report.
- [control_report.json](control_report.json): the passing 448-search keep-everything control
  for the same classifier, worker, retriever, index, and replay inputs.
- [results/question_metrics.csv](results/question_metrics.csv): all 4,980 question-agent rows.
- [results/summary_by_agent.csv](results/summary_by_agent.csv): four metrics per agent,
  stored as fractions.
- [results/comparison_by_agent.csv](results/comparison_by_agent.csv): Baseline 4 comparisons;
  deltas are percentage points.
- [results/complete.json](results/complete.json): the original remote completion record.
- [results/retention.json](results/retention.json) and
  [results/retention_by_agent.json](results/retention_by_agent.json): measured compression.
- [source/](source/): exact evaluation worker and shared historical controller notebook.

This is offline retrieval on recorded agent trajectories, not regenerated trajectories or
final-answer accuracy. Scores are not calibrated probabilities of sentence usefulness.

[All experiment comparisons](../README.md)
