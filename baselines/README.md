# Retrieval baselines

Baseline 4's Python implementation stays in `code/` because its retriever, data-loading,
indexing and evaluation modules are shared by the filtering experiments. Baselines 1 and 2
use a standalone notebook in this directory. This index links to each baseline's available
implementation, results and instructions; Baseline 4 does not need a second copy here.

| Baseline | Input and model | Code, results and instructions |
| --- | --- | --- |
| B1 | Current query, BM25 | [Baseline 1 and 2 notebook and guide](baseline_1_and_2/README.md) |
| B2 | Current query, frozen Qwen3-Embedding-0.6B | [Baseline 1 and 2 notebook and guide](baseline_1_and_2/README.md) |
| B3 | Current reasoning and query, frozen Qwen3-Embedding-0.6B | [Saved summary](../results/summary_by_agent_3.csv); select `qwen_reasoning_query` rows. The file also includes a separate BM25 reasoning/query setting. |
| B4 | Current reasoning and query, DR-Synth fine-tuned Qwen3-Embedding-0.6B | [Training and model-use guide](../docs/BASELINE4.txt), [results](../results/summary_by_agent.csv) |

The [filtering experiment index](../experiments/README.md) covers the nine filtering settings
using B4 as the frozen retrieval backbone. Baseline 3's summary is available here; its
standalone implementation is not included in this directory.
