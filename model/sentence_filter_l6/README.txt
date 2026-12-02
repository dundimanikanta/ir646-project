SELECTED SENTENCE FILTER

This directory contains a local copy of the selected MiniLM-L6 classifier:
the best/ checkpoint from ms-marco-MiniLM-L-6-v2_lr2e-05_ep5_T1_bs32_s42.
Its selected epoch is 3. The files are model.safetensors, config.json,
tokenizer.json, and tokenizer_config.json. This is a full sentence classifier;
the separate model/final_adapter/ directory contains the Qwen LoRA adapter.

The classifier files are excluded from Git and can be uploaded to Modal when
preparing the experiment. This README is tracked so the artifact location is
documented for other users.
