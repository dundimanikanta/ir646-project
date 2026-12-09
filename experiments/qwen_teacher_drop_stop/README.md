# Qwen-teacher DROP/STOP filter

Completed December 5, 2026: full DR-Synth target generation and student training, followed
by all six BrowseComp-Plus agents, 830 questions each and 127,600 searches.
Run ID: `e9b15d1c0f75fb700129`.

The frozen, fine-tuned Baseline 4 Qwen teacher tests single and joint sentence deletions
against a 4,096-document DR-Synth pool plus the eight supplied documents. It prefers a
better known-positive rank, then a larger margin over the strongest competitor. MiniLM
learns the resulting DROP, DROP_PAIR and STOP actions through cross-entropy. Only MiniLM
is trained. Inference supplies neither a retention percentage nor a score cutoff.

Training used 4,753 groups and 14,173 decision states, with 485 development groups and
1,434 states. It completed five epochs, selected epoch two, and took 50.59 minutes for
student training. Teacher generation and retrieval evaluation are additional stages.

The table below reports the complete six-agent run, including DS4 Pro. DS4 Pro has no
reasoning captured in the Baseline 4 replay and is excluded from the
[primary five-agent means](../comparison_mean.csv) and separate
[paired-bootstrap interval results](../../results/paired_bootstrap_ci.csv).
The primary means weight agents equally; the bootstrap pools valid agent/question
differences. See [averaging and confidence intervals](../README.md#averaging-and-confidence-intervals)
for the weighting distinction and interval definitions.

| Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Union R@5 |
| --- | ---: | ---: | ---: | ---: |
| Baseline 4 | 25.769 | 33.643 | 29.716 | 67.445 |
| Learned DROP/STOP | 25.766 | 33.640 | 29.711 | 67.443 |

These full-run scores are percentages averaged across six agents. The filter retained **99.9758%** of
sentences. It executed successfully but learned to choose STOP too often and provided
no retrieval improvement. Development questions were held out from MiniLM; Qwen had
already seen DR-Synth. This is not a clean held-out evaluation of the teacher.

## Files

```text
experiment.json                  Method, training and evaluation configuration
manifest.json                    Exact executed source hashes and run configuration
teacher_complete.json            Full target-generation completion
student_complete.json            Training completion and selected checkpoint metrics
student/                         Epoch history and training metrics
pipeline_report.json             Complete cloud pipeline record
results/                         Completion, question metrics, agent summaries, comparisons
```

The actual training and evaluation run through Python modules on Modal. Start with
[setup, training, inference and evaluation instructions](../../docs/LOOKAHEAD_FILTER_TRAINING.md).
The principal modules are [teacher actions](../../code/filtering/lookahead_teacher.py),
[student training and inference](../../code/filtering/lookahead_student.py), and
[the full pipeline](../../code/modal_full_lookahead_filter.py).

The training and evaluation code is committed in GitHub. Drive supplies only the
required large weights and data as separate ZIPs; see [the artifact list](../../docs/ARTIFACTS.md).
The full-project ZIP remains an optional historical package. Public Qwen base weights
are downloaded at a pinned revision. For saved-student inference, only the checkpoint
in [the model README](../../model/minilm_drop_stop/README.md) is required.

Check the committed results without Modal, model downloads or a GPU:

```bash
python3 code/verify_published_experiments.py
```
