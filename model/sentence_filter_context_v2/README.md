# Context v2 sentence-filter checkpoints

Three separately trained `cross-encoder/ms-marco-MiniLM-L-6-v2` classifiers:

| Directory | Training loss | Selected epoch | Dev teacher Spearman |
| --- | --- | ---: | ---: |
| `bce/` | Soft-target BCE | 2 | 0.5520 |
| `pairwise/` | Within-turn sentence ranking | 3 | 0.5544 |
| `hybrid/` | 0.7 ranking + 0.3 BCE | 2 | 0.5477 |

Training computation and saved outputs are in the
[v2 training notebook](../../notebooks/IR_Final_Classifier_training_v2.ipynb).
All variants reuse the original teacher-generated sentence labels. Pairwise targets order
sentences within the same search turn by their teacher scores; they do not use the seven
negative documents. The table measures agreement with the teacher, not BrowseComp retrieval.

Checkpoint binaries are supplied separately and ignored by Git. Each directory must contain:

```text
config.json
model.safetensors
tokenizer.json
tokenizer_config.json
filter_config.json
```

The vocabulary and special-token processing are embedded in `tokenizer.json`.
Match each file's SHA256 against the corresponding
[Experiment 3 configuration](../../experiments/experiment_3_context_filters/README.md).

For every sentence in the original, unfiltered reasoning sequence, the classifier receives:

```text
(search query, "[Step i/n] Previous: <previous sentence or (start)> [TARGET] Current: <sentence>")
```

Positions start at 1. Build previous-sentence context before selecting sentences.
Tokenize each pair with `max_length=384` and `truncation="longest_first"`, as recorded in
`filter_config.json`. The original BCE and document-contrastive workers use different
inputs; use [modal_filtering_context_v2.py](../../code/modal_filtering_context_v2.py).

All three checkpoints passed a Modal CPU loading/scoring check with the evaluation image's
Torch 2.7.1 and Transformers 4.53.2. Four development examples per model differed from the
saved training predictions by at most 0.00256 in raw logit. This is a compatibility check;
the completed two-agent BrowseComp results are recorded in Experiment 3.
