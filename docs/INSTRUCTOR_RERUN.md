# Reproduce the completed filtering experiments

This guide covers the five original-BCE and document-contrastive settings (`01`–`05`)
in [the experiment index](../experiments/README.md).
Use the original checkpoints supplied by the team through Google Drive to repeat their evaluation.
Retraining the classifiers is a separate route described at the end of this guide.
See [artifact delivery and placement](ARTIFACTS.md) for the required external files.
For the three context-aware settings, use the [Experiment 3 guide](../experiments/experiment_3_context_filters/README.md).
For the full Qwen-teacher experiment, use [LOOKAHEAD_FILTER_TRAINING.md](LOOKAHEAD_FILTER_TRAINING.md).

## Execution map

| Stage | Code that performs the computation | Notebook role |
| --- | --- | --- |
| Baseline 4 Qwen training, corpus encoding, raw replay | `code/modal_agentir.py` and the `agentir_*.py` modules | `code/browsecomp_dr_synth_trained_qwen06_replay.ipynb` is an optional controller |
| Original BCE teacher labels and classifier training | [Labeling notebook](../notebooks/IR_Final_Classifier_labeling.ipynb), then [training notebook](../notebooks/IR_FInal_Classifier_training.ipynb) | These notebooks contain the actual preparation and training code |
| Contrastive classifier training | [Standalone Colab notebook](../notebooks/IR_Final_Contrastive_Classifier_Colab.ipynb) | Contains the actual training code |
| BrowseComp-Plus filtering evaluation | The matching `source/modal_filtering*.py` snapshot inside each experiment | Evaluation notebooks are optional Modal controllers |

Evaluation replays the saved search queries and reasoning from six agents. It filters reasoning
sentences, preserves the search query, embeds the resulting input with the same fine-tuned Qwen
retriever, and searches the same corpus index. It does not regenerate the agents' trajectories.
The four reported measures are Evidence R@5, Evidence nDCG@10, Gold R@5, and trajectory-union R@5.

## 1. Inspect the published results before starting compute

From an existing checkout, run the verifier directly. For a new checkout:

```bash
git clone https://github.com/dundimanikanta/ir646-project.git
cd ir646-project
python3 code/verify_published_experiments.py
```

This uses only the Python standard library and checks the committed experiment bundles,
coverage, source identities, and comparisons. It does not download models or launch Modal.
The expected result is `PASS`. Published summaries are in
[comparison_by_agent.csv](../experiments/comparison_by_agent.csv) and
[comparison_mean.csv](../experiments/comparison_mean.csv).

Create the local launcher environment and authenticate to your Modal account:

```bash
python3 -m venv .venv_modal
source .venv_modal/bin/activate
python -m pip install -r code/requirements-filtering.txt
python -m modal setup
```

Local launchers need Modal and the pinned sentence splitter; model inference runs remotely.
Modal builds the CUDA image from the repository. Benchmarking, encoding, and replay allocate
paid cloud resources; see the existing budget gates in the [Baseline 4 guide](BASELINE4.txt).

## 2. Place the original checkpoint files in the checkout

Download and extract `IR646_Original_BCE_Filter.zip` and `IR646_Document_Contrastive_Filter.zip`
from the [team's Google Drive folder](https://drive.google.com/drive/folders/1OcFxFWMYAmdg7ZDeZk28teSJL_Rl_UuO),
following the download links, SHA256 checksums, and extraction instructions in
[artifact delivery and placement](ARTIFACTS.md). Preserve these names:

```text
model/
  final_adapter/                     # Qwen LoRA adapter already included in Git
    adapter_model.safetensors
    adapter_config.json
  sentence_filter_l6/                 # original BCE, selected epoch 3
    config.json
    model.safetensors
    tokenizer.json
    tokenizer_config.json
  sentence_filter_contrastive_l6/     # contrastive full run, selected epoch 1
    config.json
    model.safetensors
    tokenizer.json
    tokenizer_config.json
    special_tokens_map.json
    vocab.txt
```

If the contrastive delivery is a full training ZIP, copy the contents of its `best_model/`
directory into `model/sentence_filter_contrastive_l6/`. Copy files directly into the folders
shown above, rather than adding another nested checkpoint directory. The classifier binaries
remain ignored by Git. Check their exact bytes before launching:

```bash
python3 code/verify_instructor_assets.py
# When rerunning only one classifier family:
python3 code/verify_instructor_assets.py --classifier bce
python3 code/verify_instructor_assets.py --classifier contrastive
```

The verifier checks the Qwen adapter and the chosen classifier files against
[instructor_artifacts.json](instructor_artifacts.json). Missing or changed files must be
resolved before historical comparisons are meaningful. A matching run ID alone does not
identify matching weights.

## 3. Prepare the baseline inputs once

Choose one of the following paths. Both filtering workers require a completed Qwen adapter,
a complete 100,195-document index, all 127,600 prepared replay steps, and a completed raw
Baseline 4 replay in the Modal volume `ir646-agentir`.

**Existing prepared workspace:** use the team's workspace/environment only if you have access
and those inputs are already complete. A volume with the same name in your personal account
does not provide access to the team's data. Select its environment, then proceed to step 4:

```bash
export MODAL_ENVIRONMENT="existing-prepared-environment-name"
```

**Fresh environment:** create a separate environment to compute new results without reusing
cached filter outputs. Keep the shared baseline source files unchanged so their fingerprints
match the published run. The importer downloads pinned public source data and installs the
published Qwen adapter from this checkout; it performs no Qwen training.

```bash
IR646_ENV="ir646-instructor-rerun"
python -m modal environment create "$IR646_ENV"
export MODAL_ENVIRONMENT="$IR646_ENV"
RUN_ID="10200950ca96b1ec4d6b"
python -m modal run code/import_published_adapter.py
```

Expect `status: ready`, `training_performed: false`, and the run ID above. The helper has
been checked locally; a complete bootstrap in a new instructor cloud environment has not
been executed by the team. The underlying published baseline and filtering runs completed.
The helper rejects conflicting existing state rather than overwriting it.

Run these stages sequentially, waiting for each to finish before starting the next:

```bash
python -m modal run --detach code/modal_agentir.py \
  --mode benchmark --run-id "$RUN_ID" --precision bf16
```

The benchmark must report `complete`. It performs bounded temporary training to measure
throughput and satisfy the launcher's budget gate. Its temporary adapter is separate from
the imported published adapter and does not replace it.

```bash
python -m modal run --detach code/modal_agentir.py \
  --mode encode --run-id "$RUN_ID" --seconds 5400
```

If encoding reports `paused_at_time_limit`, repeat the same command until `complete`.
Then compute the unfiltered baseline replay:

```bash
python -m modal run --detach code/modal_agentir.py \
  --mode replay --run-id "$RUN_ID" --seconds 3600
```

Repeat replay on `paused_at_time_limit` until `complete`. Preparation fetches the corpus
and trajectories as needed. Do not launch filtering while the baseline is incomplete.
To retrain Qwen instead, follow the [Baseline 4 guide](BASELINE4.txt); that produces a newly trained
checkpoint and is distinct from evaluating the published adapter.

## 4. Select one experiment and restore its exact worker

Use a separate disposable clone for historical reruns: the copy below replaces the worker
inside `code/` with its archived version. Running the snapshot directly from `source/`
would give its relative imports and model paths the wrong location.

| Experiment folder | Worker filename | Policy |
| --- | --- | --- |
| `01_bce_fixed_50` | `modal_filtering.py` | `--keep-percent 50` |
| `02_bce_cutoff_0p05` | `modal_filtering.py` | `--keep-percent 100 --score-threshold 0.05` |
| `03_contrastive_fixed_50` | `modal_filtering_contrastive.py` | `--keep-percent 50` |
| `04_contrastive_cutoff_0p05` | `modal_filtering_contrastive.py` | `--keep-percent 100 --score-threshold 0.05` |
| `05_contrastive_cutoff_30pct` | `modal_filtering_contrastive.py` | `--keep-percent 100 --score-threshold 0.00010229985472581486` |

Set exactly one experiment configuration in the same shell. Example for experiment 1:

```bash
EXPERIMENT="01_bce_fixed_50"
WORKER="modal_filtering.py"
POLICY=(--keep-percent 50)
```

For experiment 2, replace those assignments with:

```bash
EXPERIMENT="02_bce_cutoff_0p05"
WORKER="modal_filtering.py"
POLICY=(--keep-percent 100 --score-threshold 0.05)
```

For settings 03, 04 or 05 use `WORKER="modal_filtering_contrastive.py"`, the corresponding
folder name from the table, and its policy array. These arrays work in Bash and Zsh.
Then restore and inspect the selected worker:

```bash
RUN_ID="10200950ca96b1ec4d6b"
cp "experiments/$EXPERIMENT/source/$WORKER" "code/$WORKER"
python -m modal run "code/$WORKER" --mode inspect --run-id "$RUN_ID"
```

Inspection runs on a Modal CPU container, checks prepared artifacts, loads the classifier,
and prints smoke scores. Expect `status: ready`, six classifier layers, and 127,600 searches.
Compare the printed model and worker identity with the selected `experiment.json`.

## 5. Run the control, policy sample, and complete evaluation

First run the unfiltered control using this exact worker:

```bash
python -m modal run "code/$WORKER" --mode sample \
  --run-id "$RUN_ID" --keep-percent 100 --seconds 600
```

Require `status: sample_complete` and `control_verified: true`. The 448-search control
checks reproduced baseline hit IDs and scores; it is a technical sanity check, not a
replacement for full evaluation. Stop and investigate a failed control.

```bash
python -m modal run "code/$WORKER" --mode sample \
  --run-id "$RUN_ID" "${POLICY[@]}" --seconds 600
```

Require `sample_complete`, then launch the full policy:

```bash
python -m modal run --detach "code/$WORKER" --mode full \
  --run-id "$RUN_ID" "${POLICY[@]}" --seconds 3600
```

On `paused_at_time_limit`, repeat the same full command after that invocation has finished.
Completed batches resume from the Modal volume. Never launch overlapping workers against
the same experiment state. Wait for `status: complete` and `searches_checked: 127600`.
Final evaluation has 4,980 question-agent rows: 830 questions for each of six agents.
The policy's `control_verified: false` is expected; that field is true only for the control.

A completed cached experiment returns its existing results immediately. To perform new
computation, use a fresh prepared environment with no cached filtering outputs. Do not delete
the team's existing source results to force a rerun. The source and checkpoint bytes affect
the experiment identity, so changing either creates a different experiment.

## 6. Download and compare the results

The worker prints `volume_results_dir`. Confirm it matches the selected published
`run_report.json` before using this download recipe:

```bash
VOLUME_DIR=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["volume_results_dir"])' \
  "experiments/$EXPERIMENT/run_report.json")
OUT="reproduced_results/$EXPERIMENT"
mkdir -p "$OUT"
for NAME in summary_by_agent.csv question_metrics.csv comparison_by_agent.csv complete.json; do
  python -m modal volume get ir646-agentir "$VOLUME_DIR/$NAME" "$OUT/$NAME"
done
```

If the current printed path differs, inspect the identities and use that current path for
a separately labelled new experiment. Keep downloads outside the committed experiment bundles.
Compare the three CSVs with `experiments/$EXPERIMENT/results/`; use numerical tolerance for
floating-point differences and investigate material metric or coverage differences.
Per-experiment metric CSVs use fractions; combined comparison tables use percentages and
baseline differences in percentage points. `new_searches` counts only the last invocation.

Experiment 1 mirrors local reports to `results/filtering/<mode>_keep_<percent>.json`.
The other workers use `results/filtering/worker_<hash>/`. A detached local launcher may
disconnect before mirroring its final JSON; volume checkpoints and `complete.json` persist.
Use the Modal app logs and volume state to distinguish a missing local mirror from failure.

Fixed 50% retains `max(1, round(n * 0.5))` units per nonempty reasoning in original order.
Cutoff 0.05 keeps logits at least `log(0.05 / 0.95)` and may keep zero or all units.
The same cutoff retained about 61.2% with BCE and 8.7% with the contrastive model on this
workload; contrastive sigmoid scores are not calibrated relevance probabilities.
DS4 Pro's captured reasoning was empty, so its filtering results remain unchanged.

## 7. Optional: retrain the classifiers

**Original BCE:** open the [labeling notebook](../notebooks/IR_Final_Classifier_labeling.ipynb)
in Colab with a GPU. Before its preparation cell, install `huggingface_hub`, `transformers`,
`pysbd==0.3.4`, and `scipy`; the original notebook installs dependencies only after its first
download. Keep Colab's CUDA-enabled Torch. Set `ROOT=/content/drive/MyDrive/IR-Final/data`,
then run through label preparation. Manual label-inspection cells are optional.

The pinned DR-Synth source is `Tevatron/AgentIR-data/webshaper_train.jsonl` at revision
`49de17cf11ba1ea4c5ae7699e2d146ca5d4ab6f2`. Seed 42 splits 249 original questions into
224 training and 25 development questions: 4,753/485 retrieval rows and 29,565/2,848 sentences.
The original preparation drops the seven negatives. Teacher MiniLM-L12 scores each sentence
against positive-document chunks: Qwen-tokenizer prefix cap 4,096, CE chunks 480 tokens with
100-token overlap, teacher pair limit 512 with `longest_first`, maximum chunk logit, then
sigmoid. Teacher scoring pins `7b0235231ca2674cb8ca8f022859a6eba2b1c968`.
The preceding chunk-tokenizer cell dynamically resolves its revision; check its recorded
revision against that historical value. It is not a fully pinned historical environment.

Next run the [training notebook](../notebooks/IR_FInal_Classifier_training.ipynb) through
the selected L6 training call, before the later alternative L12 run. Inputs are
`data/classifier_data/clf_train.jsonl` and `clf_dev.jsonl`; initial sanity cells also read
the generated split/label files. L6 trains on `(query, sentence)` using soft-target
`BCEWithLogitsLoss`, temperature 1, learning rate 2e-5, five epochs, batch 32, evaluation
batch 256, pair limit 256/`longest_first`, AdamW weight decay 0.01, warmup 0.1, seed 42.
Best epoch is selected by mean per-query agreement with the teacher, not BrowseComp metrics.
The historical best was epoch 3, Spearman 0.5656, saved under
`data/classifier_runs/ms-marco-MiniLM-L-6-v2_lr2e-05_ep5_T1_bs32_s42/best/`.
Copy that run's full checkpoint/tokenizer files to the BCE model folder to evaluate it as
a new run. The original L6 base revision and full dependency versions were not pinned.

**Contrastive:** open the [reusable Colab notebook](../notebooks/IR_Final_Contrastive_Classifier_Colab.ipynb),
select a T4 GPU, run its dependency cell, mount Drive, and set `MODE="full"` in settings.
The default `pilot` uses only 128/64 retrieval examples and one epoch; it is a smoke run.
Full mode downloads and hash-checks the same raw source automatically, restores the same
4,753/485 split, and trains for five epochs. Each group contains the query, one relevant
document, and its seven supplied negatives. Only MiniLM is updated; no Qwen or teacher
participates in its eight-way softmax cross-entropy loss.

The notebook pins MiniLM-L6 revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, temperature
1, learning rate 2e-5, two groups per forward, four accumulation steps, weight decay 0.01,
warmup 0.1, and seed 42. Pairs use 512 tokens with `only_second` truncation, preserving the
query. Save the best trained epoch by document-dev MRR, then CE on a tie. The historical
five-epoch run selected epoch 1: MRR 0.8664 versus pretrained 0.7531 on eight-document groups.
These document metrics differ from full-corpus BrowseComp metrics; most documents truncate.

Optional `data/classifier_data/clf_dev.jsonl` provides teacher-labelled sentence diagnostics
only. Without it, all 485 document-dev groups still validate training and choose the checkpoint;
sentence agreement is skipped. It is not training supervision. Results and `best_model/`
are saved to `data/contrastive_document_runs/full_<UTC timestamp>/` in Drive. Set
`DOWNLOAD_ZIP=True` in the final export cell to download the complete run.
The [executed full-run notebook and metrics](../experiments/contrastive_training/README.md)
record the submitted run. Training took about 19 minutes on its T4, excluding setup/downloads.

Both checkpoints reload with `AutoTokenizer.from_pretrained(checkpoint_directory)` and
`AutoModelForSequenceClassification.from_pretrained(checkpoint_directory)`. Retain the
respective 256/`longest_first` or 512/`only_second` pair encoding. Fresh retraining may select
different epochs or produce different bytes despite the same seed because hardware, library
versions, and mixed precision can differ. Label it as retraining; use the supplied verified
checkpoints when reproducing the historical four experiments.
