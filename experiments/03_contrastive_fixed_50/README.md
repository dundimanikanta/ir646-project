# Contrastive filter: fixed 50%

[Instructor rerun instructions](../../docs/INSTRUCTOR_RERUN.md)


Completed: 127,600 searches, six agents, 830 questions per agent.

MiniLM-L6 was trained on query/document groups with one relevant document and seven supplied negatives using grouped softmax cross-entropy. Sentence scoring is a transfer experiment; this model was not trained to choose a keep/drop boundary.

Keep the highest-scoring half of the sentence units, with at least one unit for nonempty reasoning. Retained units keep their original order, and the search query is preserved.

Measured sentence retention: **50.055%**. Previously nonempty reasoning passages made empty: **0**.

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
