# Completed filtering experiments

Follow the [instructor rerun guide](../docs/INSTRUCTOR_RERUN.md) for exact entry points,
checkpoint inputs, preparation, commands, completion checks, and result downloads.

Each numbered folder is one completed evaluation. It contains its configuration, result CSVs,
completion/control reports, and exact source snapshots. The frozen Baseline 4 results remain
in [../results/](../results/) so the original reproduction code keeps its expected paths.

| ID | Classifier | Sentence-selection rule |
|---|---|---|
| [01](01_bce_fixed_50/) | Original BCE MiniLM-L6 | Highest-scoring 50% |
| [02](02_bce_cutoff_0p05/) | Original BCE MiniLM-L6 | Sigmoid score ≥ 0.05 |
| [03](03_contrastive_fixed_50/) | Document-contrastive MiniLM-L6 | Highest-scoring 50% |
| [04](04_contrastive_cutoff_0p05/) | Document-contrastive MiniLM-L6 | Sigmoid score ≥ 0.05 |

All evaluations cover the same 127,600 searches and 4,980 question-agent rows.
Metrics measure offline retrieval on recorded trajectories, not final-answer accuracy.
DS4's recorded reasoning is empty, so filtering leaves its results unchanged.

## Comparison with Baseline 4

Unweighted means across six agent summaries; values are percentages.

| Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
|---|---:|---:|---:|---:|
| Baseline 4 | 25.769 | 33.643 | 29.716 | 67.445 |
| BCE filter: fixed 50% | 25.268 | 33.040 | 28.911 | 67.764 |
| BCE filter: cutoff 0.05 | 25.466 | 33.284 | 29.210 | 67.546 |
| Contrastive filter: fixed 50% | 24.080 | 31.608 | 27.500 | 67.704 |
| Contrastive filter: cutoff 0.05 | 21.448 | 28.464 | 24.461 | 66.842 |

[Per-agent comparison and baseline deltas](comparison_by_agent.csv) ·
[Mean comparison CSV](comparison_mean.csv) · [Machine-readable index](index.json)

## Interpretation

Both original BCE policies reduced the first three retrieval metrics relative to the
unfiltered baseline. The new contrastive checkpoint performed worse again under both rules.
Trajectory-union recall changes are mixed. These are descriptive comparisons; statistical
significance has not been established.

The same cutoff value did not produce the same compression: BCE cutoff 0.05 retained
61.198% of sentence units, while contrastive cutoff 0.05 retained only 8.696%.
The latter made 11,497 previously nonempty reasoning passages empty.
These scores are not calibrated probabilities of usefulness.

The [contrastive training record](contrastive_training/) explains the training change and
selected checkpoint. Ongoing cutoff experiments are kept outside this completed index.

Run the published-result checks without a GPU or Modal account:

~~~bash
python3 code/verify_published_experiments.py
~~~
