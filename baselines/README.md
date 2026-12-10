# Retrieval baselines

Baseline 4's Python implementation stays in `code/` because its retriever, data-loading,
indexing and evaluation modules are shared by the filtering experiments. Baselines 1--3
use standalone notebooks in this directory. This index links to each baseline's available
implementation, results and instructions; Baseline 4 does not need a second copy here.

| Baseline | Input and model | Code, results and instructions |
| --- | --- | --- |
| B1 | Current query, BM25 | [Baselines 1–3 folder and guide](baseline_1_and_2_and_3/README.md) |
| B2 | Current query, frozen Qwen3-Embedding-0.6B | [Baselines 1–3 folder and guide](baseline_1_and_2_and_3/README.md) |
| B3 | Current reasoning and query, frozen Qwen3-Embedding-0.6B | [Baseline 3 notebook](baseline_1_and_2_and_3/Baselines_3.ipynb), [guide](baseline_1_and_2_and_3/README.md), [saved summary](../results/summary_by_agent_3.csv) (`qwen_reasoning_query` rows; also includes `bm25_reasoning_query`) |
| B4 | Current reasoning and query, DR-Synth fine-tuned Qwen3-Embedding-0.6B | [Training and model-use guide](../docs/BASELINE4.txt), [results](../results/summary_by_agent.csv) |

The [filtering experiment index](../experiments/README.md) covers the nine filtering settings
using B4 as the frozen retrieval backbone.
