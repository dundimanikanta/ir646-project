"""Five-agent changes from Baseline 4 with 95% paired bootstrap intervals (resampling questions).

Run from the repository root:  python3 code/paired_bootstrap_ci.py  ->  writes results/paired_bootstrap_ci.csv
DS4 Pro is excluded because Baseline 4 reads no reasoning for it, so filtering cannot change it.
Only the Python standard library is used.
"""
import csv
import random
from collections import defaultdict
from pathlib import Path

SETTINGS = {
    "Original BCE: fixed 50%": "experiments/01_bce_fixed_50",
    "Original BCE: cutoff 0.05": "experiments/02_bce_cutoff_0p05",
    "Document-contrastive: fixed 50%": "experiments/03_contrastive_fixed_50",
    "Document-contrastive: cutoff 0.05": "experiments/04_contrastive_cutoff_0p05",
    "Document-contrastive: pooled 30% cutoff": "experiments/05_contrastive_cutoff_30pct",
    "Context BCE: fixed 50%": "experiments/experiment_3_context_filters/all_agents/bce",
    "Context pairwise: fixed 50%": "experiments/experiment_3_context_filters/all_agents/pairwise",
    "Context hybrid: fixed 50%": "experiments/experiment_3_context_filters/all_agents/hybrid",
    "Qwen-teacher: learned DROP/STOP": "experiments/qwen_teacher_drop_stop",
}
AGENTS = ["tongyi-dr", "gpt-oss-120b-high", "qwen35-35b-a3b", "kimi26", "glm51"]
METRICS = ["evidence_recall_5", "evidence_ndcg_10", "gold_recall_5", "trajectory_union_recall_5"]
RESAMPLES, SEED = 10_000, 646


def load(path):
    rows = {}
    with open(path, newline="") as handle:
        for r in csv.DictReader(handle):
            if r["agent"] in AGENTS:
                rows[(r["agent"], r["qid"])] = r
    return rows


def number(value):
    return None if value in ("", "None", "nan") else float(value)


def main(root=Path(".")):
    base = load(root / "results/question_metrics.csv")
    out = []
    for name, folder in SETTINGS.items():
        filt = load(root / folder / "results/question_metrics.csv")
        assert filt.keys() == base.keys(), name
        row = {"setting": name}
        for m in METRICS:
            by_question = defaultdict(list)       # qid -> per-agent differences (percentage points)
            for key in sorted(base):
                b, f = number(base[key][m]), number(filt[key][m])
                if b is not None and f is not None:
                    by_question[key[1]].append(100 * (f - b))
            qids = sorted(by_question)
            total = sum(len(v) for v in by_question.values())
            mean = sum(sum(v) for v in by_question.values()) / total
            rng = random.Random(SEED)
            boots = []
            for _ in range(RESAMPLES):
                picks = [by_question[rng.choice(qids)] for _ in qids]
                boots.append(sum(map(sum, picks)) / sum(map(len, picks)))
            boots.sort()
            row[m] = round(mean, 4)
            row[m + "_ci_low"] = round(boots[int(0.025 * RESAMPLES)], 4)
            row[m + "_ci_high"] = round(boots[int(0.975 * RESAMPLES) - 1], 4)
        out.append(row)
        print(name, {m: (row[m], row[m + "_ci_low"], row[m + "_ci_high"]) for m in METRICS})
    target = root / "results/paired_bootstrap_ci.csv"
    with open(target, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print("wrote", target)


if __name__ == "__main__":
    main()
