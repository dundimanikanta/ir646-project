CONTRASTIVE MINILM-L6 CHECKPOINT

Full MiniLM-L6 weights and tokenizer from the Colab run
full_20261202T063640_625108Z. The selected checkpoint is epoch 1.
Training used the current search query with one relevant document and seven
supplied negatives, optimized using grouped softmax cross-entropy.

Encode query/sentence pairs with max_length=512 and truncation="only_second".
The model returns raw logits. A sigmoid transform does not calibrate relevance.
Use code/modal_filtering_contrastive.py for the separate retrieval experiment.

Training metrics and sentence diagnostics:
results/filtering/contrastive_training/full_20261202T063640_625108Z/

Weights and tokenizer assets are local and excluded from Git.
