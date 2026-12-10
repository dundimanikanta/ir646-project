# Notebooks Guide

This directory contains the six Colab notebooks used for Experiments 1–3. Four notebooks execute teacher labeling and classifier training, while two are optional Modal evaluation-controller wrappers preserved alongside them.

For documented command-line reproduction, follow the rerun guides instead of the evaluation-controller notebooks:
- Experiments 1 and 2: [Instructor rerun guide](../docs/INSTRUCTOR_RERUN.md)
- Experiment 2 executed training record: [Contrastive training record](../experiments/contrastive_training/README.md)
- Experiment 3: [Context-aware filters guide](../experiments/experiment_3_context_filters/README.md)
- Experiment 4: [Lookahead DROP/STOP training and inference guide](../docs/LOOKAHEAD_FILTER_TRAINING.md)

## Notebook Inventory

| Notebook | Experiment(s) | Role | Status / Notes |
| --- | --- | --- | --- |
| [`IR_Final_Classifier_labeling.ipynb`](IR_Final_Classifier_labeling.ipynb) | Experiments 1 & 3 | Teacher labeling | Generates soft MiniLM-L12 sentence labels from DR-Synth. |
| [`IR_FInal_Classifier_training.ipynb`](IR_FInal_Classifier_training.ipynb) | Experiment 1 | Training (required) | Trains the original pointwise BCE filter (`ms-marco-MiniLM-L-6-v2`). **Not stale** despite `_v2` below (note the capital `I` in `FInal`). |
| [`IR_Final_Contrastive_Classifier_Colab.ipynb`](IR_Final_Contrastive_Classifier_Colab.ipynb) | Experiment 2 | Training (required) | Trains the document-contrastive MiniLM filter. Defaults to `MODE = "pilot"`; set `MODE = "full"` to reproduce Experiment 2. |
| [`IR_Final_Classifier_training_v2.ipynb`](IR_Final_Classifier_training_v2.ipynb) | Experiment 3 | Training (required) | Trains Context-BCE, Context-Pairwise, and Context-Hybrid filters. |
| [`IR_Final_Filtering_evaluation.ipynb`](IR_Final_Filtering_evaluation.ipynb) | Experiment 1 | Optional evaluation controller | Thin Colab wrapper around `code/modal_filtering.py`; documented reruns invoke Python/Modal directly. |
| [`IR_Final_Contrastive_Filtering_evaluation.ipynb`](IR_Final_Contrastive_Filtering_evaluation.ipynb) | Experiment 2 | Optional evaluation controller | Thin Colab wrapper around `code/modal_filtering_contrastive.py`; kept in `notebooks/` because `modal_filtering_contrastive.py` (`--mode both`) references its path here. |

## Important Notes

- **`IR_FInal_Classifier_training.ipynb` is not stale.** Although [`IR_Final_Classifier_training_v2.ipynb`](IR_Final_Classifier_training_v2.ipynb) has a `_v2` suffix, the two notebooks train different experimental models: the original notebook trains Experiment 1's query-and-sentence BCE filter, whereas `_v2` trains Experiment 3's context-aware filters (`prev_pos` formatting with `bce`, `pairwise`, and `hybrid` objectives).
- **Experiment 2 defaults to pilot mode.** Cell 3 of [`IR_Final_Contrastive_Classifier_Colab.ipynb`](IR_Final_Contrastive_Classifier_Colab.ipynb) sets `MODE = "pilot"` (128 training / 64 development examples, 1 epoch). Change this to `MODE = "full"` (4,753 training / 485 development examples, 5 epochs) to reproduce the published Experiment 2 checkpoint.
- **Why the two optional evaluation notebooks remain here.** Evaluation computation runs in Python workers on Modal (`code/modal_filtering*.py`), and historical snapshots are also stored under `experiments/*/source/`. Both evaluation-controller notebooks stay in `notebooks/` to preserve recorded paths—in particular, [`../code/modal_filtering_contrastive.py`](../code/modal_filtering_contrastive.py) copies `notebooks/IR_Final_Contrastive_Filtering_evaluation.ipynb` when running `--mode both`.
- **Experiment 4 (`qwen_teacher_drop_stop`) has no training notebook.** Qwen teacher target generation, student training, and evaluation all run via Python on Modal through [`../code/start_full_filter.py`](../code/start_full_filter.py) and [`../code/modal_full_lookahead_filter.py`](../code/modal_full_lookahead_filter.py) (see [LOOKAHEAD_FILTER_TRAINING.md](../docs/LOOKAHEAD_FILTER_TRAINING.md)).
- **Other notebooks in the repository.** Standalone notebooks for Baselines 1–3 live under [`../baselines/baseline_1_and_2_and_3/`](../baselines/baseline_1_and_2_and_3/README.md), and the historical Baseline 4 replay controller notebook is [`../code/browsecomp_dr_synth_trained_qwen06_replay.ipynb`](../code/browsecomp_dr_synth_trained_qwen06_replay.ipynb).
