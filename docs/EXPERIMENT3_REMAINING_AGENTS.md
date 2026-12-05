# Experiment 3: record of the four-agent extension

All three filters completed the four-agent extension and six-agent merge on December 5,
2026. The detached app stopped at 1:57 PM Eastern.
[Completed Modal app](https://modal.com/apps/manikantaganeni/main/ap-wrRfSlRcrq6yStso9jzdKk):
`ap-wrRfSlRcrq6yStso9jzdKk`; coordinator `fc-01M93E8R6TZVV55653DES9E8R1`.

For a fresh rerun, use the [Experiment 3 setup and six-agent command](../experiments/experiment_3_context_filters/README.md).
The account-specific extension launcher described here records how the published results
were completed; it is not the fresh-instructor setup path.

## Coverage and outputs

The original Tongyi-DR/GPT-OSS cohort had 46,739 searches and 1,660 question-agent rows per
filter. The extension added Qwen3.5-35B-A3B, DS4 Pro, Kimi K2.6, and GLM 5.1, each with all
830 questions: another 80,861 searches and 3,320 rows per filter. No classifier was retrained.
Both cohorts use the same Context BCE, pairwise, and hybrid checkpoints at fixed 50%, the
same frozen Baseline 4 Qwen retriever, corpus index, and metric definitions.

```text
experiments/experiment_3_context_filters/
  bce/, pairwise/, hybrid/            Original two-agent reports and CSVs
  remaining_agents/<variant>/        Added four-agent reports and CSVs
  remaining_agents/control_alignment.json
  remaining_agents/extension_pipeline.json
  remaining_agents/source/           Exact extension source snapshots
  all_agents/<variant>/results/      Combined six-agent question metrics and summaries
  all_agents/<variant>/merge_report.json
  all_agents/comparison_by_agent.csv
  all_agents/comparison_mean.csv
```

Each combined filter has 4,980 unique agent/question rows, exactly 830 questions per agent,
and 127,600 searches. All 1,660 original rows remain unchanged. Question-level means reproduce
the reported per-agent and six-agent metrics. Per-filter question and summary CSVs use
fractions; combined comparisons use percentages and percentage-point changes.

The combined results represent two disjoint completed cohorts, rather than one newly
recomputed six-agent cloud run. DS4's 23,848 captured reasonings are empty. Its tiny identical
metric drift across variants is consistent with numerical ranking variation from subset
batch grouping and must not be attributed to sentence filtering.

## Original execution and controls

The historical workspace was `manikantaganeni`, profile `ir646-new`. Its extension launcher
required a separately prepared runtime at `../.runtime/context_v2_remaining_four50`, the
complete input archive, and a populated `ir646-context-drop-stop` source volume. It verified
six historical baseline source files and all 15 classifier checkpoint files before submission.
These local/cloud prerequisites are not created by cloning GitHub.

Bootstrap copied the previously transferred baseline artifacts and pinned Qwen snapshot into
the `ir646-agentir` volume expected by the original evaluator. It did not retrain Qwen or
re-encode the corpus. The coordinator ran controls and samples, resumed all three complete
four-agent evaluations, and automatically merged the results. Laptop disconnection did not
interrupt the detached cloud run.

The frozen evaluation worker SHA256 is
`2d622982498f2534c79c89b17139326da8afabf9d374107be73c19eb7bc9eba5`.
Checkpoint SHA256 values are recorded in the original per-variant `experiment.json` files.
All filters retain `max(1, round(n * 0.5))` sentences in original order, using 384-token
query/sentence pairs with original previous-sentence and position context.

The initial app `ap-sdXE2DMMhoWVEJAX8GVq56` failed the keep-everything control before full
filtered evaluation. Selecting the four-agent cohort changed encoder/FAISS batch boundaries
and produced a score mismatch. The resumed run recomputed complete original global
64-search batches for controls, applied the unchanged hit-ranking and `1e-4` score checks,
then assembled the selected controls from those freshly validated results. The original
worker checked those controls again. Maximum fresh-reference score difference was
`4.172325e-7`; no tolerance was relaxed. The ten original batches and 320 selected control
searches are recorded in `remaining_agents/control_alignment.json`. The initial failure is
preserved under `remaining_agents/attempts/`.

The extension report in `ir646-agentir` is:

```text
/agentir/filtering/10200950ca96b1ec4d6b/extensions/1b5eea3cdedcd0c10158/extension_pipeline.json
```

Combined remote outputs are under
`/agentir/experiment3_remaining4/1b5eea3cdedcd0c10158/family/all_agents/`, with
`merge_complete.json` in the parent cohort directory. The downloaded reports and CSVs in
the repository can be inspected without access to this account.

## Rebuild the merge locally

With the separately supplied checkpoints in `model/sentence_filter_context_v2/`, run from
the repository root:

```bash
python3 code/merge_context_v2_extension.py
```

The merger checks completion, passing controls, worker/checkpoint identities, disjoint
question coverage, exact search counts, and summary values before writing `all_agents/`.
It preserves both source cohorts. `--experiment-root` and `--baseline-questions` support
another exported result tree. Missing rows are never filled from another filter.

The merger's CPU-only fixture checks run from `code/`:

```bash
python3 -m unittest filtering.test_context_v2_extension_merge -v
```
