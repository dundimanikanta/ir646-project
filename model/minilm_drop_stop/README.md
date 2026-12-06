# Full Qwen-teacher MiniLM filter checkpoint

Place the supplied checkpoint files directly in this directory:

```text
filter_config.json
heads.safetensors
encoder/
  config.json
  model.safetensors
tokenizer/
  tokenizer_config.json
  special_tokens_map.json
  tokenizer.json
  vocab.txt
```

The complete checkpoint is supplied as `IR646_Qwen_Teacher_Filter.zip` in the
team's Drive folder. Extract it at the repository root to populate this directory. Large weights are distributed separately from GitHub;
the [team Drive folder](https://drive.google.com/drive/folders/1OcFxFWMYAmdg7ZDeZk28teSJL_Rl_UuO) contains the [uploaded filter ZIP](https://drive.google.com/file/d/1fyGLAdK5xhNyH-MVVikEW4ANHtix7sTn/view?usp=drivesdk). See the
[setup, inference, and training guide](../../docs/LOOKAHEAD_FILTER_TRAINING.md)
for checkpoint verification, installation, and exact commands.

This is the `minilm_context_single_pair_stop_v1` checkpoint from full run
`e9b15d1c0f75fb700129`, selected at epoch two. It contains the MiniLM encoder,
sentence-attention layer, single-deletion/pair-deletion/STOP heads, and tokenizer.
It filters reasoning without loading Qwen or downloading public weights. Frozen
Qwen supplies retrieval measurements during target generation.

The full evaluation retained 99.9758% of sentences and did not improve Baseline 4.
This checkpoint is supplied to reproduce the completed experiment.
