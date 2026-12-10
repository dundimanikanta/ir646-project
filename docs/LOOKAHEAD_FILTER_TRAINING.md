# Reproduce the full Qwen-teacher DROP/STOP experiment

This is the completed full DR-Synth training and BrowseComp-Plus evaluation of
the MiniLM single-deletion, pair-deletion, and learned STOP filter. It is separate
from Experiment 3's BCE, pairwise, and hybrid filters.

The actual run uses **Python files on Modal**. No notebook is executed. Source
files are in [`code/`](../code/), and completed reports and CSVs are in
[`experiments/qwen_teacher_drop_stop/`](../experiments/qwen_teacher_drop_stop/).

| File | Purpose |
| --- | --- |
| [`code/start_full_filter.py`](../code/start_full_filter.py) | Verify and upload complete inputs, then submit detached |
| [`code/modal_full_lookahead_filter.py`](../code/modal_full_lookahead_filter.py) | Prepare inputs, generate teacher targets, train MiniLM, and evaluate BrowseComp |
| [`code/filtering/lookahead_teacher.py`](../code/filtering/lookahead_teacher.py) | Generate single-deletion, pair-deletion, and STOP targets |
| [`code/filtering/lookahead_student.py`](../code/filtering/lookahead_student.py) | Student architecture, training, loading, and inference |

Other imported modules provide sentence splitting and shared Baseline 4 model,
retrieval, and metric helpers. `agentir_training.py` is mounted by the shared
Modal image but is not executed by this experiment.

## Required data and weights

All training and evaluation code is in GitHub. Obtain only the required large
artifacts from the [team's Drive folder](https://drive.google.com/drive/folders/1OcFxFWMYAmdg7ZDeZk28teSJL_Rl_UuO); all required ZIPs are uploaded and their file sizes verified. The full-project
`IR646_Qwen_Teacher_Full_Run.zip` is an optional historical delivery, not a prerequisite.
See [artifact delivery and placement](ARTIFACTS.md).

Download only the ZIPs required for your task:

| ZIP | Needed for |
| --- | --- |
| `IR646_Qwen_Teacher_Filter.zip` | Saved-student inference; extract at the repository root |
| `IR646_Qwen_Teacher_Targets.zip` | Optional student-only training; extract at the repository root |
| `baseline_inputs.zip` | Complete target generation, training and evaluation; copy unchanged into `data/` |

The saved student is not needed for training from scratch, and cached targets are
not needed when regenerating targets with Qwen. Exact file sizes and checksums
are in [instructor_artifacts.json](instructor_artifacts.json). No splitting or
reassembly is required. No original Modal account access is needed when inputs
are supplied.

The `baseline_inputs.zip` input archive is 660,190,761 bytes, with SHA256
`2701fd4ae373e229163ae533d71b65da4412ea1ba1871f6c45b0bbf838fb23dd`.
It contains raw DR-Synth, the 4,096-document teacher pool and vectors, cached
group vectors, the Qwen adapter, all BrowseComp replay inputs and judgments,
the 100,195-document index, and Baseline 4 predictions. It preserves some older
training-state files: for student-only retraining, use the supplied
`data/teacher_targets/` files instead.

Public pretrained Qwen base weights are downloaded separately. Cloud setup
downloads them at the pinned revision. The saved MiniLM student includes its
encoder and tokenizer and can load without a base-model download.

## Local setup

Use Python 3.11. Run the remaining commands from the cloned repository root:

```bash
git clone https://github.com/dundimanikanta/ir646-project.git
cd ir646-project
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements-filtering.txt
cp /path/to/downloads/baseline_inputs.zip data/baseline_inputs.zip
```

This installs the launcher and sentence splitter. The Modal image installs its
pinned CUDA, PyTorch, Transformers, PEFT, FAISS, and FlashAttention dependencies
on an A100-80GB. A local GPU is not required to submit the full run. Initial
cloud preparation needs internet to download the pinned public models.

## Full training and evaluation on Modal

Authenticate to your own workspace:

```bash
python -m modal token new --profile YOUR_PROFILE --no-activate
```

In a working copy of [`code/modal_full_lookahead_filter.py`](../code/modal_full_lookahead_filter.py),
change the `WORKSPACE` constant from `manikantaganeni` to your own Modal workspace
name. The source in Git matches the completed historical run. Changing this
constant intentionally produces a new source fingerprint and run ID. Keep the
shared baseline inference helpers unchanged: their hashes identify the stored
retriever and index.

Replace `YOUR_PROFILE` and `YOUR_WORKSPACE`, then launch:

```bash
python code/start_full_filter.py \
  --profile YOUR_PROFILE --workspace YOUR_WORKSPACE \
  --archive data/baseline_inputs.zip
```

The launcher verifies every archive payload, uploads it, and submits a detached
coordinator. Once submission returns app and call IDs, the cloud run continues
after the laptop disconnects. The local receipt is
`results/filtering/drop_stop/full_run_launch.json`.

The coordinator automatically:

1. Generates targets for all 4,753 training and 485 development groups.
2. Trains MiniLM for up to 20 epochs, with development-loss early stopping after
   three epochs without improvement, and selects a completed trained epoch.
3. Replays all 127,600 searches across six agents and 830 questions each.

Completed teacher groups and evaluation batches are saved between cloud calls.
Interrupted student training restarts because optimizer-state resume is not
implemented. The original pipeline took approximately 4.5 hours, including
50.59 minutes of MiniLM training.

Use the app and bundle IDs in your receipt to inspect the run:

```bash
python -m modal app logs --profile YOUR_PROFILE YOUR_APP_ID
python -m modal volume get --profile YOUR_PROFILE ir646-context-drop-stop \
  context_drop_stop/full_launches/YOUR_BUNDLE_ID/pipeline_report.json \
  results/full_filter_pipeline.json
```

The report contains your new run ID. Download its complete outputs with:

```bash
python -m modal volume get --profile YOUR_PROFILE ir646-context-drop-stop \
  context_drop_stop/full_runs/YOUR_RUN_ID \
  results/reproduced_qwen_teacher
```

Completion requires `pipeline_report.json` with `status: complete` and
`browsecomp/complete.json` covering six agents, 830 questions each, and 127,600
searches. Periodic `progress.json` can retain its last intermediate update.
Outputs include teacher states, `student/best_model/`, training history, and
`browsecomp/{question_metrics.csv,summary_by_agent.csv,comparison.json}`.

## Use the saved student locally

Install student dependencies and extract its complete checkpoint:

```bash
python -m pip install -r code/requirements-student.txt
unzip /path/to/downloads/IR646_Qwen_Teacher_Filter.zip
```

From the repository root:

```bash
PYTHONPATH=code python - <<'PY'
from filtering.lookahead_student import load_filter, select_sentences
from filtering.drop_stop_teacher import split_reasoning, rebuild

model, tokenizer = load_filter("model/minilm_drop_stop", device="cpu")
query = "Which company introduced the product?"
reasoning = "The company name needs checking. The product was released in 2020."
spans = split_reasoning(reasoning)
sentences = [reasoning[a:b] for a, b in spans]
selected = select_sentences(model, tokenizer, query, sentences, device="cpu")
print(selected["actions"])
print(rebuild(reasoning, spans, selected["retained_indices"]))
PY
```

Use `device="cuda"` for an available CUDA GPU. This filters reasoning only;
the complete Modal pipeline also retrieves documents and computes metrics.
The supplied checkpoint usually chooses STOP, as reported below.

## Retrain only MiniLM from cached targets

This skips Qwen target generation. It requires a CUDA GPU and internet for the
pinned MiniLM initialization. With student dependencies installed:

```bash
unzip /path/to/downloads/IR646_Qwen_Teacher_Targets.zip
PYTHONPATH=code python - <<'PY'
import json
from pathlib import Path
from filtering.lookahead_student import train_lookahead_student

def rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]

data = Path("data/teacher_targets")
train_lookahead_student(
    rows(data / "train_states.jsonl"), rows(data / "dev_states.jsonl"),
    "model/retrained_minilm_drop_stop",
    model_name="cross-encoder/ms-marco-MiniLM-L6-v2",
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    max_epochs=20, patience=3, max_pairs=128, max_seconds=None, device="cuda",
)
PY
```

## Method and completed results

The frozen teacher is Baseline 4's fine-tuned `Qwen/Qwen3-Embedding-0.6B`, revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. It tests single deletions and up to
128 sentence pairs against the relevant document, seven supplied negatives, and
the cached 4,096-document pool, merging identical truncated document inputs.
Its objective first improves known-positive rank, then its cosine margin against
the strongest competitor. A deletion must strictly improve this objective;
otherwise the target is STOP. Other pool documents are unjudged.

The student starts from `cross-encoder/ms-marco-MiniLM-L6-v2`. It uses 384-token
query/sentence windows, sentence attention, and heads for single deletion,
symmetric pair deletion, and STOP. Cross-entropy trains these actions; only
MiniLM is updated. Inference sees the query and reasoning and chooses deletions
until STOP wins. No retention percentage, score cutoff, or relevance labels
are supplied.

Historical run `e9b15d1c0f75fb700129` completed on December 5, 2026. All 5,238
groups produced 14,173 training and 1,434 development states. AdamW used learning
rate `2e-5`, accumulation four, and seed 42. Five epochs and 17,720 optimizer
updates completed with zero skipped updates; epoch two was selected.

All 127,600 saved search steps and 4,980 agent/question rows completed. Agents
were replayed rather than regenerated. The following full-run means include all six
agents, including DS4 Pro. DS4 Pro has no reasoning captured in the Baseline 4 replay
and is excluded from the [primary five-agent means](../experiments/comparison_mean.csv)
and separate [paired-bootstrap interval results](../results/paired_bootstrap_ci.csv).
The primary means weight agents equally; the bootstrap pools valid agent/question
differences. See [averaging and confidence intervals](../experiments/README.md#averaging-and-confidence-intervals)
for the weighting distinction and interval definitions.

| Setting | Evidence R@5 | Evidence nDCG@10 | Gold R@5 | Trajectory-union R@5 |
| --- | ---: | ---: | ---: | ---: |
| Baseline 4 | 25.769 | 33.643 | 29.716 | 67.445 |
| Qwen-teacher student filter | 25.766 | 33.640 | 29.711 | 67.443 |

The student retained 3,695,139 of 3,696,034 sentences (**99.9758%**), removing 895.
Only 464 formatted retrieval inputs changed. Baseline hits are reused only when
the formatted input is exactly unchanged. On cached development states, the
student predicted STOP 94.7001% of the time; action accuracy was 33.5425%, versus
33.8215% for always STOP. This completed experiment produced negligible filtering
and tiny retrieval decreases, not an improvement over Baseline 4.

Training/development are split by original question (224/25 questions), making
development unseen by MiniLM. Frozen Qwen had already seen DR-Synth, and the
fixed pool was used in exploratory development. These limit interpretation of
teacher targets and development scores. BrowseComp provides downstream metrics,
not training supervision.

## CPU checks

With launcher and student requirements installed, run from the repository root:

```bash
PYTHONPATH=code HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 python -m unittest \
  filtering.test_lookahead_teacher filtering.test_lookahead_student \
  filtering.test_full_filter_archive -v
```

These 15 checks use local CPU fixtures, covering targets, gradients, checkpoint
loading, completed-epoch selection, and archive validation. They start no Modal jobs.
