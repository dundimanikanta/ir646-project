"""Verify the two completed contrastive-filter replays locally; no cloud calls."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
WORKER = PROJECT / "code/modal_filtering_contrastive.py"
METRICS = ("evidence_recall_5", "evidence_ndcg_10", "gold_recall_5",
           "trajectory_union_recall_5")
IDENTITIES = ("run_id", "adapter", "index", "steps", "classifier_id", "worker_sha256")
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def close(actual, expected, label):
    require(math.isfinite(float(actual)) and math.isclose(float(actual), float(expected),
            rel_tol=1e-10, abs_tol=1e-10), label)


def main():
    worker_sha = hashlib.sha256(WORKER.read_bytes()).hexdigest()
    reports = PROJECT / "results/filtering" / ("worker_" + worker_sha[:20])
    control = json.loads((reports / "sample_keep_100.json").read_text())
    require(control["status"] == "sample_complete" and control["control_verified"]
            and control["keep_percent"] == 100, "Keep-all control did not pass")
    require(control["run_id"] == "10200950ca96b1ec4d6b"
            and control["searches_checked"] == control["sample_searches"] == 448,
            "Keep-all control has different run or sample coverage")
    require(control["worker_sha256"] == worker_sha, "Worker changed since control")
    model = PROJECT / "model/sentence_filter_contrastive_l6"
    classifier_id = fingerprint({name: hashlib.sha256((model / name).read_bytes()).hexdigest()
                                 for name in MODEL_FILES})
    require(control["classifier_id"] == classifier_id, "Classifier differs from control")
    raw_summary = {r["agent"]: r for r in read_csv(PROJECT / "results/summary_by_agent.csv")}
    raw_questions = {(r["agent"], r["qid"]): r
                     for r in read_csv(PROJECT / "results/question_metrics.csv")}
    require(len(raw_summary) == 6 and len(raw_questions) == 4980, "Baseline coverage differs")
    variants = {"Baseline 4": raw_summary}
    verified = []
    for key, policy in (("keep_050", {"keep_percent": 50}),
                        ("threshold_0p05", {"score_threshold": 0.05})):
        full = json.loads((reports / f"full_{key}.json").read_text())
        require(full["status"] == "complete"
                and full["searches_checked"] == full["searches_total"] == 127600,
                f"{key}: incomplete full replay")
        common = {k: full[k] for k in IDENTITIES}
        require(all(common[k] == control[k] for k in IDENTITIES), f"{key}: identity mismatch")
        require(all(full.get(k) == v for k, v in policy.items()), f"{key}: wrong policy")
        require(not ("keep_percent" in full and "score_threshold" in full), f"{key}: mixed policies")
        require(full["experiment_id"] == fingerprint({**common, **policy}), f"{key}: wrong experiment")
        folder = reports / key
        question_rows = read_csv(folder / "question_metrics.csv")
        questions = {(r["agent"], r["qid"]): r for r in question_rows}
        require(len(question_rows) == len(questions) == 4980
                and questions.keys() == raw_questions.keys(),
                f"{key}: question coverage differs")
        summary = {r["agent"]: r for r in read_csv(folder / "summary_by_agent.csv")}
        require(summary.keys() == raw_summary.keys(), f"{key}: agent coverage differs")
        for qid, row in questions.items():
            raw = raw_questions[qid]
            require(all(row[k] == raw[k] for k in ("n_searches", "empty_reasonings")),
                    f"{key}: search coverage differs at {qid}")
            require(all(bool(row[m]) == bool(raw[m]) for m in METRICS),
                    f"{key}: metric availability differs at {qid}")
        for agent, row in summary.items():
            group = [q for (a, _), q in questions.items() if a == agent]
            require(len(group) == int(row["questions"]) == 830, f"{key}: question count")
            require(sum(int(q["n_searches"]) for q in group) == int(row["searches"]),
                    f"{key}: search count")
            for metric in METRICS:
                values = [float(q[metric]) for q in group if q[metric] != ""]
                close(row[metric], sum(values) / len(values), f"{key}/{agent}/{metric}: mean")
                if agent == "ds4pro":
                    close(row[metric], raw_summary[agent][metric], f"{key}: empty-reasoning control")
        comparison = read_csv(folder / "comparison_by_agent.csv")
        require(len(comparison) == 24, f"{key}: comparison coverage")
        require({(r["agent"], r["metric"]) for r in comparison}
                == {(a, m) for a in raw_summary for m in METRICS}, f"{key}: repeated comparisons")
        for row in comparison:
            agent, metric = row["agent"], row["metric"]
            baseline, filtered = float(raw_summary[agent][metric]), float(summary[agent][metric])
            close(row["baseline"], baseline, f"{key}: baseline comparison")
            close(row["filtered"], filtered, f"{key}: filtered comparison")
            close(row["delta_percentage_points"], 100 * (filtered - baseline), f"{key}: delta")
        variants["Contrastive " + key] = summary
        verified.append({"policy": key, "experiment_id": full["experiment_id"], "searches": 127600})
    old = PROJECT / "experiments"
    for label, path in (
        ("BCE keep_050", old / "01_bce_fixed_50/results/summary_by_agent.csv"),
        ("BCE threshold_0p05", old / "02_bce_cutoff_0p05/results/summary_by_agent.csv"),
    ):
        variants[label] = {r["agent"]: r for r in read_csv(path)}
    rows = [{"agent": agent, "setting": label,
             **{metric + "_percent": 100 * float(summary[agent][metric]) for metric in METRICS}}
            for agent in raw_summary for label, summary in variants.items()]
    with (reports / "comparison_all_experiments.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"status": "passed", "worker_sha256": worker_sha,
              "classifier_id": classifier_id, "policies": verified,
              "agents": 6, "question_agent_rows_per_policy": 4980}
    (reports / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
