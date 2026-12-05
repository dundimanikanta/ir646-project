# Qwen-teacher filtering modules

The completed full experiment uses a frozen Baseline 4 Qwen teacher to generate
single-sentence deletion, pair-deletion and STOP targets. MiniLM learns those actions.
See [the training and inference guide](../../docs/LOOKAHEAD_FILTER_TRAINING.md).

| Module | Role in the full run |
| --- | --- |
| `lookahead_teacher.py` | Candidate actions, rank/margin objective and teacher trajectories |
| `lookahead_student.py` | MiniLM architecture, training, checkpoint loading and inference |
| `drop_stop_teacher.py` | DR-Synth preparation, sentence splitting and reconstruction |
| `drop_stop_student.py` | Shared sentence-input formatting and checkpoint helpers |
| `context_drop_stop.py` | Shared contextual policy constants and helpers |
| `drop_stop_training.py`, `drop_stop_pool_eval.py`, `teacher_usefulness.py` | Shared training, retrieval and input helpers |
| `context_v2_control_alignment.py` | Historical Experiment 3 extension control alignment |

The full pipeline starts at `code/start_full_filter.py`. Earlier BCE, contrastive
and context-aware classifiers use the separate `code/modal_filtering*.py` workers
and training notebooks. The [experiment index](../../experiments/README.md) maps them.

Focused CPU tests, from the repository root after installing launcher and student requirements:

```bash
PYTHONPATH=code HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 python -m unittest \
  filtering.test_lookahead_teacher filtering.test_lookahead_student \
  filtering.test_full_filter_archive -v
```
