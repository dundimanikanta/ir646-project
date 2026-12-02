# Contrastive classifier training

The executed [full-run notebook](IR_Final_Contrastive_Classifier_full_run.ipynb) contains the
Colab outputs. The reusable [Colab training notebook](../../notebooks/IR_Final_Contrastive_Classifier_Colab.ipynb)
downloads pinned DR-Synth data and starts with a small pilot.

Full training used 4,753 retrieval examples from 224 original questions; development used
485 examples from 25 different questions. Each retrieval example supplied one relevant
document and seven negatives. The scalar MiniLM-L6 head was trained using eight-way
softmax cross-entropy. Five epochs completed; **epoch 1** was selected by document-dev MRR.
Only MiniLM was updated; Qwen and the old teacher were not part of this training loss.

Classifier pairs use 512 tokens with only_second truncation. This differs from the
original BCE filter's 256/longest_first setting, so this is not a loss-only ablation.
Most documents were truncated; the document-ranking gains concern the retained prefixes.

Document-dev MRR improved from 0.7531 to 0.8664. Mean per-query sentence agreement with the
existing teacher stayed approximately flat, 0.4530 to 0.4526. Teacher agreement is a
weak-label diagnostic rather than human relevance or BrowseComp retrieval accuracy.

The selected model and tokenizer belong in model/sentence_filter_contrastive_l6/.
Model binaries and raw datasets are excluded from this repository.
