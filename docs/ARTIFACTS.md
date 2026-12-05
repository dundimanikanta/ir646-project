# Large artifacts: Drive delivery and setup

Code, notebooks, configurations, compact reports and result CSVs are committed to Git.
The Qwen fine-tuned LoRA adapter is also committed in `model/final_adapter/`.
Filter checkpoints, raw data, corpus indexes, full search caches and ZIP deliveries are
kept outside Git. They are required for model inference or recomputation, not for checking
the published result CSVs.

**[Team Drive folder](https://drive.google.com/drive/folders/1OcFxFWMYAmdg7ZDeZk28teSJL_Rl_UuO) — artifact uploads pending.** The three classifier ZIPs and the separate Qwen artifact folder below are prepared locally
in the repository's ignored `exports/` folder. Upload these artifacts to the team's Drive
folder, The folder URL is recorded in
[instructor_artifacts.json](instructor_artifacts.json). Files have been prepared locally;
their presence in Drive has not yet been verified. No original Modal account access is needed to rerun the
latest full experiment when its input data is supplied.

## Files to upload

| File | ZIP size | Contents |
| --- | ---: | --- |
| `IR646_Original_BCE_Filter.zip` | 83.5 MB | Original BCE checkpoint |
| `IR646_Document_Contrastive_Filter.zip` | 84.1 MB | Document-contrastive checkpoint |
| `IR646_Experiment3_Context_Filters.zip` | 250.6 MB | Three context checkpoints: BCE, pairwise, hybrid |
| `qwen_teacher/model/minilm_drop_stop/` | 96.0 MB | Complete trained student for inference |
| `qwen_teacher/data/baseline_inputs.zip` | 660.2 MB | Inputs for complete target generation, training and evaluation |
| `qwen_teacher/data/teacher_targets/` | About 62 MB | Optional cached targets for student-only training |

All Qwen-teacher training and evaluation code is in GitHub. Its Drive delivery
contains only weights and data, prepared locally under `exports/qwen_teacher/`.
The Qwen fine-tuned adapter is already in Git and also preserved in the input archive.
Public Qwen base weights are downloaded at pinned revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` during Modal setup.

The previously prepared `IR646_Qwen_Teacher_Full_Run.zip` remains available locally
as an optional historical sharing package. It is not required for a GitHub rerun
and does not need to be uploaded to Drive.

SHA256 checksums of the prepared deliveries:

```text
075eadbc0a1751a3d7265343c7d295857a06e06270ae1eb285473cad02e9eadf  IR646_Original_BCE_Filter.zip
75ba5a58b908756d7df5e4bf50ce3276ab003c69fb2798f90f2f9cb4acaa2525  IR646_Document_Contrastive_Filter.zip
01841bf1ae7da33d01414d7220822d54119cd424ce989747134d59c05eae907c  IR646_Experiment3_Context_Filters.zip
5fdfbe3c6fd0959ce068c57235169e2b79929ae47a24a579a351fa4d96be2f86  IR646_Qwen_Teacher_Full_Run.zip
```

Check a downloaded file with `shasum -a 256 /path/to/ARCHIVE.zip`.
Exact per-checkpoint file sizes and hashes are in
[instructor_artifacts.json](instructor_artifacts.json).

## Place the original and Experiment 3 checkpoints

Extract the first three ZIPs from the repository root. They already contain their
`model/` directory prefix:

```bash
unzip /path/to/IR646_Original_BCE_Filter.zip
unzip /path/to/IR646_Document_Contrastive_Filter.zip
unzip /path/to/IR646_Experiment3_Context_Filters.zip
python3 code/verify_instructor_assets.py --classifier bce
python3 code/verify_instructor_assets.py --classifier contrastive
python3 code/verify_instructor_assets.py --classifier context
```

Expected locations:

```text
model/sentence_filter_l6/                       Original BCE
model/sentence_filter_contrastive_l6/           Document-contrastive
model/sentence_filter_context_v2/{bce,pairwise,hybrid}/
```

Each checkpoint must remain in its own directory. Do not add an extra nested checkpoint
folder. The [instructor guide](INSTRUCTOR_RERUN.md) explains baseline input preparation
for the legacy workers; the [Experiment 3 guide](../experiments/experiment_3_context_filters/README.md)
uses the same prepared baseline.

## Place the latest Qwen-teacher artifacts

Download only the required files from `qwen_teacher/` on Drive, preserving the
folder layout. From the repository root:

```bash
# Inference with the saved filter:
mkdir -p model/minilm_drop_stop
cp -R /path/to/shared-artifacts/qwen_teacher/model/minilm_drop_stop/. model/minilm_drop_stop/
python3 code/verify_instructor_assets.py --classifier drop-stop

# Complete target generation, training and BrowseComp evaluation:
cp /path/to/shared-artifacts/qwen_teacher/data/baseline_inputs.zip data/baseline_inputs.zip

# Optional: train only MiniLM from cached teacher targets:
mkdir -p data/qwen_teacher_targets
cp /path/to/shared-artifacts/qwen_teacher/data/teacher_targets/*_states.jsonl data/qwen_teacher_targets/
```

The 660.2 MB inner input archive contains raw DR-Synth, the frozen retriever adapter,
teacher pool and vectors, BrowseComp replay inputs and judgments, the complete document
index and the saved Baseline 4 predictions. Its SHA256 is
`2701fd4ae373e229163ae533d71b65da4412ea1ba1871f6c45b0bbf838fb23dd`.
Upload this input archive directly; the current launcher verifies and reads this format.
The latest cached student targets are supplied separately in `data/teacher_targets/`.
Use those for student-only retraining, not older state files inside the inner archive.

Follow [the full training and inference guide](LOOKAHEAD_FILTER_TRAINING.md) for setup,
workspace selection, launches and result downloads. The GitHub code performs the actual
computation; the external Drive files supply its large inputs and saved checkpoints.

Public source data and model revisions are pinned by the code. Fresh training can produce
different weights; use the supplied hash-verified checkpoints to evaluate the published
models. Earlier Colab training environments were not fully captured, as noted in their guides.
