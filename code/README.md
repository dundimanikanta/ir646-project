# Code guide

Every file stays at this path because guides, experiment manifests and launch commands
refer to it. This page only groups the files by purpose. Run commands from the
repository root unless a guide says otherwise.

## Check results (no GPU, no Modal)

| File | Purpose |
| --- | --- |
| `verify_published_experiments.py` | Checks all nine committed result bundles; standard library only. **Start here.** |
| `verify_contrastive_filtering.py` | Checks the two completed document-contrastive replays |
| `verify_context_v2_results.py` | Checks Experiment 3's committed results |
| `verify_instructor_assets.py` | Checks downloaded checkpoint files before a GPU rerun; fails until the [artifacts](../docs/ARTIFACTS.md) are in place |
| `paired_bootstrap_ci.py` | Computes five-agent pooled paired-bootstrap intervals from saved question scores; writes `results/paired_bootstrap_ci.csv` |

The primary comparison table uses equal-agent means. The bootstrap pools valid
agent/question differences, which gives slightly different weights when questions
have no searches. Both exclude DS4 Pro. See
[averaging and confidence intervals](../experiments/README.md#averaging-and-confidence-intervals)
for the exact definitions and six-agent full-run coverage.

## Baselines 1, 2, and 3: frozen BM25 and Qwen

The [standalone notebooks and rerun guide](../baselines/baseline_1_and_2_and_3/README.md)
contain BM25 and frozen Qwen retrieval (query-only B1/B2 and reasoning+query B3), saved
results, Colab/local setup and export instructions. No Modal worker or training is required.

## Baseline 4 retriever (Qwen3-Embedding-0.6B)

See the [Baseline 4 guide](../docs/BASELINE4.txt).

| File | Purpose |
| --- | --- |
| `modal_agentir.py` | Modal entry point; by default runs a small benchmark, never full training |
| `modal_agentir_postprocess.py` | Corpus encoding and trajectory replay stages |
| `agentir_config.py` | Experiment settings and cost arithmetic |
| `agentir_data.py` | Pinned data preparation |
| `agentir_training.py` | Tevatron/DeepSpeed training worker |
| `agentir_workload.py` | Bounded GPU workloads |
| `agentir_deepspeed.json` | DeepSpeed configuration used in training |
| `import_published_adapter.py` | Prepares data and imports the published adapter; no training |
| `browsecomp_dr_synth_trained_qwen06_replay.ipynb` | Original controller notebook; historical, see the Baseline 4 guide |

## Sentence-filter evaluations

| Experiment | Launch | Worker |
| --- | --- | --- |
| Settings 01–02: original BCE | `modal run` per the instructor guide | `modal_filtering.py` |
| Settings 03–05: document-contrastive | `modal run` per the instructor guide | `modal_filtering_contrastive.py` |
| Experiment 3: context BCE, pairwise, hybrid | `start_context_v2.py` | `modal_filtering_context_v2.py` |
| Qwen-teacher DROP/STOP | `start_full_filter.py` | `modal_full_lookahead_filter.py` |
| Context DROP ablation (supporting run; not in the results table) | `start_context_drop_stop.py` | `modal_context_drop_stop.py` |

Helpers: `prepare_context_transfer.py` downloads reusable inputs from an existing Modal
volume, and `merge_context_v2_extension.py` combines Experiment 3's two-agent and
four-agent runs. Rerun steps are in the [instructor guide](../docs/INSTRUCTOR_RERUN.md),
the [Experiment 3 guide](../experiments/experiment_3_context_filters/README.md) and the
[Qwen-teacher guide](../docs/LOOKAHEAD_FILTER_TRAINING.md).

## `filtering/` package

Shared modules for the Qwen-teacher and context filters, and their unit tests
(`filtering/test_*.py`). See [filtering/README.md](filtering/README.md).

## Requirements

| File | Installs |
| --- | --- |
| `requirements-modal.txt` | Modal client for local launches; ML packages install inside the Modal image |
| `requirements-filtering.txt` | The above plus `pysbd` sentence splitting |
| `requirements-student.txt` | PyTorch and Transformers for local filter-student work and tests |
