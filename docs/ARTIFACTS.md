# Weights and data on Drive

Training/evaluation code, notebooks, configurations and compact result CSVs are in GitHub.
The fine-tuned Qwen LoRA adapter is included in `model/final_adapter/`.
Large filter checkpoints and prepared data are supplied separately through the
[team Drive folder](https://drive.google.com/drive/folders/1OcFxFWMYAmdg7ZDeZk28teSJL_Rl_UuO).
All six ZIPs are uploaded; names and file sizes match the local originals.
Check the published SHA256 values after downloading to verify file contents.
Consult `drive_upload_status` and each file's
`download_url` in [instructor_artifacts.json](instructor_artifacts.json).

The local delivery folder is `exports/drive_upload/`. It contains these six complete
ZIPs and checksums. No splitting or reassembly is required.

| ZIP | Size | Contents |
| --- | ---: | --- |
| [IR646_Original_BCE_Filter.zip](https://drive.google.com/file/d/1uXXuTsn1iSZpZEL-3vyWgEsXDqifGkZT/view?usp=drivesdk) | 83.5 MB | Original BCE checkpoint |
| [IR646_Document_Contrastive_Filter.zip](https://drive.google.com/file/d/1KtVyuFGw3NaejujnXWn0MZHkDs2HO3eR/view?usp=drivesdk) | 84.1 MB | Document-contrastive checkpoint |
| [IR646_Experiment3_Context_Filters.zip](https://drive.google.com/file/d/19cFkguJKljTsinkQeoxhcEow5KJrWAtu/view?usp=drivesdk) | 250.6 MB | Three context checkpoints: BCE, pairwise, hybrid |
| [IR646_Qwen_Teacher_Filter.zip](https://drive.google.com/file/d/1fyGLAdK5xhNyH-MVVikEW4ANHtix7sTn/view?usp=drivesdk) | 87.5 MB | Complete trained DROP/STOP student |
| [IR646_Qwen_Teacher_Targets.zip](https://drive.google.com/file/d/1Wume2hwEKpyAyAqiJoNVlWm3ovHWyWar/view?usp=drivesdk) | 13.1 MB | Optional cached teacher targets for student-only training |
| [baseline_inputs.zip](https://drive.google.com/file/d/1RRCV5XRvy59QrldvK5FPQ5hxczHTTmgh/view?usp=drivesdk) | 660.2 MB | Inputs for full target generation, training and evaluation |

The first three ZIPs support the earlier filtering settings. The final three support
the Qwen-teacher experiment. For saved-student inference, only the filter ZIP is needed.
For full training and evaluation, only `baseline_inputs.zip` is needed; teacher targets
and new student weights are generated during that run. For student-only retraining,
use the optional cached-target ZIP.

## Extract the files

From the repository root, extract whichever checkpoint ZIPs you need:

```bash
unzip /path/to/downloads/IR646_Original_BCE_Filter.zip
unzip /path/to/downloads/IR646_Document_Contrastive_Filter.zip
unzip /path/to/downloads/IR646_Experiment3_Context_Filters.zip
unzip /path/to/downloads/IR646_Qwen_Teacher_Filter.zip
```

These preserve their `model/` paths. Validate separately supplied checkpoints:

```bash
python3 code/verify_instructor_assets.py --classifier bce
python3 code/verify_instructor_assets.py --classifier contrastive
python3 code/verify_instructor_assets.py --classifier context
python3 code/verify_instructor_assets.py --classifier drop-stop
```

For full Qwen-teacher training/evaluation, keep the input archive intact:

```bash
cp /path/to/downloads/baseline_inputs.zip data/baseline_inputs.zip
```

It contains raw DR-Synth, the 4,096-document teacher pool and vectors, the Qwen adapter,
all BrowseComp replay inputs and judgments, the complete 100,195-document index and
Baseline 4 predictions. The launcher verifies and reads this ZIP directly.
For optional student-only retraining:

```bash
unzip /path/to/downloads/IR646_Qwen_Teacher_Targets.zip
```

This creates `data/teacher_targets/{train_states.jsonl,dev_states.jsonl}`. Use these
latest targets rather than the older exploratory state files inside the input archive.

Follow the [legacy instructor guide](INSTRUCTOR_RERUN.md),
[Experiment 3 guide](../experiments/experiment_3_context_filters/README.md), or
[Qwen-teacher training/inference guide](LOOKAHEAD_FILTER_TRAINING.md) for commands.
The optional historical `IR646_Qwen_Teacher_Full_Run.zip` is not required.

## Checksums and pretrained weights

Check downloads with `shasum -a 256 /path/to/FILE.zip`:

```text
075eadbc0a1751a3d7265343c7d295857a06e06270ae1eb285473cad02e9eadf  IR646_Original_BCE_Filter.zip
75ba5a58b908756d7df5e4bf50ce3276ab003c69fb2798f90f2f9cb4acaa2525  IR646_Document_Contrastive_Filter.zip
01841bf1ae7da33d01414d7220822d54119cd424ce989747134d59c05eae907c  IR646_Experiment3_Context_Filters.zip
b46778025263d148783dd15d3ea8de19c37013bbca9a13927765f604137ae25d  IR646_Qwen_Teacher_Filter.zip
c4fd02cee78871cd30990a28564b32ec0bd5ee782fc05cb8c86526be6bcba3d3  IR646_Qwen_Teacher_Targets.zip
2701fd4ae373e229163ae533d71b65da4412ea1ba1871f6c45b0bbf838fb23dd  baseline_inputs.zip
```

Per-checkpoint file hashes are in [instructor_artifacts.json](instructor_artifacts.json).
Public pretrained Qwen base weights are downloaded during setup at pinned revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`; the code applies the fine-tuned adapter.
The saved MiniLM filter contains its complete encoder, learned heads and tokenizer,
so loading it does not require downloading its base model.

Earlier Colab training environments were not fully captured, as noted in their guides.
Fresh training may produce different weights; use hash-verified supplied checkpoints
when evaluating the published models.
