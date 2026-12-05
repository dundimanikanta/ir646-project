"""Verify and combine Experiment 3's disjoint two-agent and four-agent evaluations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENTS = ("tongyi-dr", "gpt-oss-120b-high", "qwen35-35b-a3b", "ds4pro", "kimi26", "glm51")
VARIANTS = ("bce", "pairwise", "hybrid")
METRICS = ("evidence_recall_5", "evidence_ndcg_10", "gold_recall_5", "trajectory_union_recall_5")
IDENTITY = ("run_id", "adapter", "index", "steps", "classifier_id", "worker_sha256", "variant", "filter_config")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    require(path.is_file(), "Missing completed result file: " + str(path))
    return json.loads(path.read_text())


def read_csv(path):
    require(path.is_file(), "Missing completed result file: " + str(path))
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def close(first, second, message):
    require(math.isclose(float(first), float(second), rel_tol=0, abs_tol=1e-12), message)


def load_cohort(folder, variant, agents, baseline_questions, expected_questions):
    report = read_json(folder / "run_report.json")
    results = folder / "results" if (folder / "results/question_metrics.csv").is_file() else folder
    complete = read_json(results / "complete.json")
    control = read_json(folder / "control_report.json")
    require(report == complete and report["status"] == "complete", "Incomplete or conflicting cohort report")
    require(report["variant"] == variant and report["keep_percent"] == 50, "Wrong filter or retention policy")
    require(report["selected_agents"] == list(agents), "Unexpected cohort agent selection")
    require(control["status"] == "sample_complete" and control["control_verified"]
            and control["keep_percent"] == 100, "Missing passing baseline control")
    require(all(report[key] == control[key] for key in IDENTITY + ("selected_agents", "cohort_id")),
            "Control and completed evaluation identities differ")
    questions = read_csv(results / "question_metrics.csv")
    indexed = {(row["agent"], row["qid"]): row for row in questions}
    expected = {key: row for key, row in baseline_questions.items() if key[0] in agents}
    require(len(questions) == len(indexed) == expected_questions * len(agents)
            and indexed.keys() == expected.keys(), "Missing, duplicated, or unexpected question rows")
    for key, row in indexed.items():
        require(all(row[name] == expected[key][name] for name in ("n_searches", "empty_reasonings")),
                "Original trajectory coverage changed")
        for metric in METRICS:
            if row[metric] == "":
                require(metric != METRICS[-1] and int(row["n_searches"]) == 0,
                        "A scored question is missing a metric")
            else:
                value = float(row[metric])
                require(math.isfinite(value) and 0 <= value <= 1, "Invalid question metric")
    count = sum(int(row["n_searches"]) for row in questions)
    require(report["searches_checked"] == report["searches_total"] == count, "Incomplete search coverage")
    summaries = read_csv(results / "summary_by_agent.csv")
    require(len(summaries) == len(agents) and {row["agent"] for row in summaries} == set(agents),
            "Summary cohort is incomplete")
    for row in summaries:
        group = [item for item in questions if item["agent"] == row["agent"]]
        require(int(row["questions"]) == len(group) == expected_questions, "Questions per agent differ")
        require(int(row["searches"]) == sum(int(item["n_searches"]) for item in group), "Search totals differ")
        for metric in METRICS:
            values = [float(item[metric]) for item in group if item[metric] != ""]
            close(row[metric], sum(values) / len(values), "Summary does not reproduce from question metrics")
        saved = [item for item in report["summary"] if item["agent"] == row["agent"]]
        require(len(saved) == 1, "Report summary agent is missing or duplicated")
        for name in ("questions", "searches") + METRICS:
            close(row[name], saved[0][name], "CSV and completion report summary differ")
    return report, questions, summaries


def merge_results(family, baseline_question_path, expected_questions=830, expected_searches=127600,
                  checkpoint_root=None):
    """Validate everything before writing combined files; preserve both source cohorts."""
    family = Path(family)
    project = family.parent.parent
    baseline_rows = read_csv(Path(baseline_question_path))
    baseline_questions = {(row["agent"], row["qid"]): row for row in baseline_rows}
    require(len(baseline_rows) == len(baseline_questions) == len(AGENTS) * expected_questions,
            "Baseline does not cover all six agents exactly once per question")
    require(Counter(row["agent"] for row in baseline_rows) == Counter({a: expected_questions for a in AGENTS}),
            "Unexpected baseline agents")
    require(sum(int(row["n_searches"]) for row in baseline_rows) == expected_searches,
            "Baseline search coverage differs")
    worker_sha = digest(family / "source/modal_filtering_context_v2.py")
    validated, baseline = {}, {}
    for variant in VARIANTS:
        config = read_json(family / variant / "experiment.json")
        hashes = config["checkpoint_files_sha256"]
        checkpoint_id = hashlib.sha256(json.dumps(hashes, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
        for name, sha in hashes.items():
            path = (Path(checkpoint_root) / variant / name if checkpoint_root is not None
                    else project / config["checkpoint_directory"] / name)
            require(path.is_file() and digest(path) == sha, "Missing or changed checkpoint: " + str(path))
        cohorts = [load_cohort(family / variant, variant, AGENTS[:2], baseline_questions, expected_questions),
                   load_cohort(family / "remaining_agents" / variant, variant, AGENTS[2:],
                               baseline_questions, expected_questions)]
        before, after = cohorts[0][0], cohorts[1][0]
        require(all(before[key] == after[key] for key in IDENTITY), "Two cohorts used different experiment identities")
        require(before["worker_sha256"] == worker_sha == config["worker_sha256"], "Frozen worker checksum differs")
        require(before["classifier_id"] == checkpoint_id and before["filter_config"] == config["filter_config"],
                "Checkpoint identity or configuration differs")
        questions = cohorts[0][1] + cohorts[1][1]
        summaries = cohorts[0][2] + cohorts[1][2]
        require(len({(r["agent"], r["qid"]) for r in questions}) == len(AGENTS) * expected_questions,
                "Source cohorts overlap")
        require(sum(int(r["n_searches"]) for r in questions) == expected_searches,
                "Merged evaluation is incomplete")
        for report, _, _ in cohorts:
            require({item["agent"] for item in report["baseline_summary"]} == set(report["selected_agents"]),
                    "Baseline summary has the wrong cohort")
            for item in report["baseline_summary"]:
                agent = item["agent"]
                for metric in METRICS:
                    values = [float(row[metric]) for row in baseline_rows
                              if row["agent"] == agent and row[metric] != ""]
                    close(item[metric], sum(values) / len(values), "Saved baseline summary differs from original questions")
                if agent in baseline:
                    require(item == baseline[agent], "Variants use different baselines")
                baseline[agent] = item
        validated[variant] = {"questions": questions, "summary": summaries,
                              "source_reports": [str(family / variant / "run_report.json"),
                                                 str(family / "remaining_agents" / variant / "run_report.json")],
                              "classifier_id": checkpoint_id, "source_cohorts": [before["cohort_id"], after["cohort_id"]]}
    settings = {"Baseline4": baseline}
    settings.update({"Context " + variant: {row["agent"]: row for row in data["summary"]}
                     for variant, data in validated.items()})
    comparisons = []
    for agent in AGENTS:
        for setting, summary in settings.items():
            row = {"agent": agent, "setting": setting, "keep_percent": 100 if setting == "Baseline4" else 50}
            row.update({metric: 100 * float(summary[agent][metric]) for metric in METRICS})
            row.update({metric + "_delta_pp": 100 * (float(summary[agent][metric]) - float(baseline[agent][metric]))
                        for metric in METRICS})
            comparisons.append(row)
    means = []
    for setting in settings:
        group = [row for row in comparisons if row["setting"] == setting]
        means.append({"setting": setting, "agents": len(AGENTS),
                      **{key: sum(row[key] for row in group) / len(group)
                         for key in METRICS + tuple(metric + "_delta_pp" for metric in METRICS)}})
    output = family / "all_agents"
    for variant, data in validated.items():
        folder = output / variant
        write_csv(folder / "results/question_metrics.csv", data["questions"])
        write_csv(folder / "results/summary_by_agent.csv", data["summary"])
        write_csv(folder / "results/comparison_by_agent.csv",
                  [row for row in comparisons if row["setting"] == "Context " + variant])
        report = {"status": "complete", "implementation": "combined_disjoint_cohorts_v1",
                  "selected_agents": list(AGENTS), "questions_per_agent": expected_questions,
                  "question_agent_rows": len(data["questions"]), "searches": expected_searches,
                  "variant": variant, "keep_percent": 50, "classifier_id": data["classifier_id"],
                  "worker_sha256": worker_sha, "source_reports": data["source_reports"],
                  "source_cohorts": data["source_cohorts"]}
        (folder / "merge_report.json").write_text(json.dumps(report, indent=2) + "\n")
    write_csv(output / "comparison_by_agent.csv", comparisons)
    write_csv(output / "comparison_mean.csv", means)
    write_csv(output / "baseline_question_metrics.csv", baseline_rows)
    write_csv(output / "baseline_summary_by_agent.csv", [baseline[agent] for agent in AGENTS])
    return {"status": "complete", "agents": len(AGENTS), "questions_per_agent": expected_questions,
            "question_agent_rows_per_filter": len(baseline_rows), "searches_per_filter": expected_searches,
            "variants": list(VARIANTS), "output": str(output)}


def merge_experiment(experiment_root, expected_questions=830, expected_total_searches=127600,
                     baseline_questions_path=None, checkpoint_root=None):
    family = Path(experiment_root)
    baseline = (Path(baseline_questions_path) if baseline_questions_path is not None
                else family.parent.parent / "results/question_metrics.csv")
    return merge_results(family, baseline, expected_questions, expected_total_searches, checkpoint_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", "--experiment-root", dest="family", type=Path,
                        default=ROOT / "experiments/experiment_3_context_filters")
    parser.add_argument("--baseline-questions", type=Path, default=ROOT / "results/question_metrics.csv")
    args = parser.parse_args()
    print(json.dumps(merge_experiment(args.family, baseline_questions_path=args.baseline_questions), indent=2))


if __name__ == "__main__":
    main()
