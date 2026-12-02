# BCE filter: fixed 50%

[Instructor rerun instructions](../../docs/INSTRUCTOR_RERUN.md)


Completed: 127,600 searches, six agents, 830 questions per agent.

The original MiniLM-L6 student was trained on query/sentence pairs using soft-target BCE against MiniLM-L12 teacher scores.

Keep the highest-scoring half of the sentence units, with at least one unit for nonempty reasoning. Retained units keep their original order, and the search query is preserved.

This rule keeps max(1, round(n × 0.5)) units in each nonempty reasoning. A separate pooled sentence-retention measurement was not saved for this historical run.

## Files

- [experiment.json](experiment.json): classifier, policy, encoding, coverage, and source identity.
- [results/summary_by_agent.csv](results/summary_by_agent.csv): four metrics for each agent, as fractions.
- [results/question_metrics.csv](results/question_metrics.csv): all 4,980 question-agent rows.
- [results/comparison_by_agent.csv](results/comparison_by_agent.csv): 24 comparisons against Baseline 4; deltas are percentage points.
- [run_report.json](run_report.json): completed evaluation report.
- [control_report.json](control_report.json): passing keep-everything baseline control.
- [source/](source/): exact worker and controller notebook used for this experiment.

Use the shared baseline modules in [../../code/](../../code/) and the model location recorded in experiment.json.
Snapshots assume the original code/ and notebooks/ locations; to rerun an exact historical snapshot,
copy it to its recorded location in a separate checkout. Current workers support both policies.
Large model weights and Modal caches are shared separately.

[All experiment comparisons](../README.md)
