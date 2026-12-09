"""Read-only checks of the committed experiment bundles; standard library only."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ("evidence_recall_5", "evidence_ndcg_10", "gold_recall_5",
           "trajectory_union_recall_5")
PRIMARY_AGENTS = ("tongyi-dr", "gpt-oss-120b-high", "qwen35-35b-a3b", "kimi26", "glm51")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def require(value, label):
    if not value:
        raise ValueError(label)


def close(actual, expected, label):
    require(math.isfinite(float(actual)) and math.isclose(float(actual), float(expected),
            rel_tol=1e-10, abs_tol=1e-10), label)


def read_json(path):
    return json.loads(path.read_text())


def check_results(folder, baseline_questions, baseline):
    rows = read_csv(folder / "question_metrics.csv")
    questions = {(r["agent"], r["qid"]): r for r in rows}
    require(len(rows) == len(questions) == 4980 and questions.keys() == baseline_questions.keys(),
            f"Question coverage: {folder}")
    require(sum(int(r["n_searches"]) for r in rows) == 127600, "Search count")
    for key, row in questions.items():
        require(all(row[k] == baseline_questions[key][k] for k in ("n_searches", "empty_reasonings")),
                "Original trajectory coverage changed")
    summaries = read_csv(folder / "summary_by_agent.csv")
    summary = {r["agent"]: r for r in summaries}
    require(len(summaries) == len(summary) == 6 and summary.keys() == baseline.keys(), "Agent coverage")
    for agent, row in summary.items():
        group = [r for r in rows if r["agent"] == agent]
        require(len(group) == int(row["questions"]) == 830, "Questions per agent")
        require(sum(int(r["n_searches"]) for r in group) == int(row["searches"]), "Agent searches")
        for metric in METRICS:
            values = [float(r[metric]) for r in group if r[metric] != ""]
            require(values and all(math.isfinite(v) and 0 <= v <= 1 for v in values), "Metric range")
            close(row[metric], sum(values) / len(values), "Question macro average")
    return rows, summary


def check_context(family, baseline_questions, baseline):
    from merge_context_v2_extension import AGENTS, IDENTITY, load_cohort

    worker_sha = hashlib.sha256((family / "source/modal_filtering_context_v2.py").read_bytes()).hexdigest()
    summaries = {}
    for variant in ("bce", "pairwise", "hybrid"):
        config = read_json(family / variant / "experiment.json")
        cohorts = [load_cohort(family / variant, variant, AGENTS[:2], baseline_questions, 830),
                   load_cohort(family / "remaining_agents" / variant, variant, AGENTS[2:],
                               baseline_questions, 830)]
        before, after = cohorts[0][0], cohorts[1][0]
        require(all(before[k] == after[k] for k in IDENTITY), "Context cohort identities differ")
        checkpoint_id = hashlib.sha256(json.dumps(config["checkpoint_files_sha256"], sort_keys=True,
                                                   ensure_ascii=False).encode()).hexdigest()[:20]
        require(before["classifier_id"] == checkpoint_id and before["filter_config"] == config["filter_config"],
                "Context checkpoint configuration differs")
        require(before["worker_sha256"] == worker_sha == config["worker_sha256"], "Context worker source differs")
        folder = family / "all_agents" / variant
        merge = read_json(folder / "merge_report.json")
        require(merge["status"] == "complete" and merge["implementation"] == "combined_disjoint_cohorts_v1"
                and merge["selected_agents"] == list(AGENTS) and merge["variant"] == variant
                and merge["keep_percent"] == 50 and merge["questions_per_agent"] == 830
                and merge["question_agent_rows"] == 4980 and merge["searches"] == 127600,
                "Context merge completion/coverage")
        require(merge["classifier_id"] == checkpoint_id and merge["worker_sha256"] == worker_sha
                and merge["source_cohorts"] == [before["cohort_id"], after["cohort_id"]], "Context merge identities")
        rows, summary = check_results(folder / "results", baseline_questions, baseline)
        require(rows == cohorts[0][1] + cohorts[1][1], "Context merge changed source question rows")
        require(read_csv(folder / "results/summary_by_agent.csv") == cohorts[0][2] + cohorts[1][2],
                "Context merge changed source summaries")
        for report, _, _ in cohorts:
            for row in report["baseline_summary"]:
                for metric in METRICS:
                    close(row[metric], baseline[row["agent"]][metric], "Context reference baseline")
        comparisons = read_csv(folder / "results/comparison_by_agent.csv")
        require(len(comparisons) == 6 and {r["agent"] for r in comparisons} == baseline.keys(),
                "Context comparison coverage")
        for row in comparisons:
            for metric in METRICS:
                close(row[metric], 100 * float(summary[row["agent"]][metric]), "Context comparison")
                close(row[metric + "_delta_pp"],
                      100 * (float(summary[row["agent"]][metric]) - float(baseline[row["agent"]][metric])),
                      "Context baseline delta")
        summaries["context_" + variant + "_fixed_50"] = summary
    return summaries


def check_qwen(folder, baseline_questions, baseline):
    manifest = read_json(folder / "manifest.json")
    require(len(manifest["source_sha256"]) == 15, "Qwen source manifest coverage")
    for name, expected in manifest["source_sha256"].items():
        require(hashlib.sha256((ROOT / "code" / name).read_bytes()).hexdigest() == expected,
                "Qwen executed source differs: " + name)
    config = read_json(folder / "experiment.json")
    pipeline = read_json(folder / "pipeline_report.json")
    teacher = read_json(folder / "teacher_complete.json")
    student = read_json(folder / "student_complete.json")
    report = read_json(folder / "results/complete.json")
    require(all(r["status"] == "complete" for r in (pipeline, teacher, student, report))
            and pipeline["stage"] == "complete", "Qwen pipeline completion")
    require(pipeline["run_id"] == config["run_id"] == teacher["run_id"] == report["run_id"]
            and pipeline["teacher"] == teacher and pipeline["student"] == student
            and pipeline["evaluation"] == report, "Qwen completion reports conflict")
    require(student == read_json(folder / "student/training_metrics.json"), "Qwen student reports conflict")
    for name, expected in (("train_groups", 4753), ("dev_groups", 485),
                           ("train_states", 14173), ("dev_states", 1434)):
        require(teacher[name] == student[name] == config["training"][name] == expected,
                "Qwen full training coverage: " + name)
    require(student["selected_checkpoint_trained"] and not student["time_limit_reached"]
            and student["time_limit_seconds"] is None and student["partial_epoch"] is None
            and student["skipped_updates"] == 0 and student["optimizer_updates"] > 0,
            "Qwen full training was truncated or untrained")
    history = read_json(folder / "student/history.json")
    require(len(history) == student["actual_epochs"] == config["training"]["actual_epochs"] == 5
            and [r["epoch"] for r in history] == list(range(1, len(history) + 1)), "Qwen training history")
    best = min(history, key=lambda r: r["dev"]["loss"])
    require(best["epoch"] == student["best_epoch"] == config["training"]["best_epoch"] == 2,
            "Qwen checkpoint selection")
    close(best["dev"]["loss"], student["best_dev_action_loss"], "Qwen selected dev loss")
    audit = read_json(folder / "data_audit.json")
    require(audit["source_rows"] == 5238 and audit["selected_train_rows"] == 4753
            and audit["selected_dev_rows"] == 485 and len(set(audit["train_question_ids"])) == 224
            and len(set(audit["dev_question_ids"])) == 25
            and set(audit["train_question_ids"]).isdisjoint(audit["dev_question_ids"]), "Qwen data split")
    _, summary = check_results(folder / "results", baseline_questions, baseline)
    require(report["agents"] == 6 and report["questions_per_agent"] == 830
            and report["searches"] == 127600 and report["corpus_documents"] == 100195,
            "Qwen full evaluation coverage")
    require(len(report["summary"]) == 6, "Qwen report summary coverage")
    for row in report["summary"]:
        for name in ("questions", "searches") + METRICS:
            close(row[name], summary[row["agent"]][name], "Qwen report summary")
    comparisons = read_json(folder / "results/comparison.json")
    require(comparisons == report["comparison"] and len(comparisons) == 6
            and {r["agent"] for r in comparisons} == baseline.keys(), "Qwen comparison coverage")
    for row in comparisons:
        for metric in METRICS:
            close(row[metric]["baseline"], baseline[row["agent"]][metric], "Qwen comparison baseline")
            close(row[metric]["filtered"], summary[row["agent"]][metric], "Qwen comparison filtered")
            close(row[metric]["difference"], float(summary[row["agent"]][metric])
                  - float(baseline[row["agent"]][metric]), "Qwen comparison difference")
    return summary


def main():
    experiments = ROOT / "experiments"
    catalog = read_json(experiments / "index.json")
    index = catalog["experiments"]
    require(len(index) == 5, "Expected five legacy filtering settings")
    raw = read_csv(ROOT / "results/question_metrics.csv")
    baseline_questions = {(r["agent"], r["qid"]): r for r in raw}
    baseline = {r["agent"]: r for r in read_csv(ROOT / "results/summary_by_agent.csv")}
    require(len(raw) == len(baseline_questions) == 4980 and len(baseline) == 6,
            "Baseline coverage")
    summaries = {"baseline4": baseline}
    identities = ("run_id", "adapter", "index", "steps", "classifier_id", "worker_sha256")
    for entry in index:
        folder = experiments / entry["directory"]
        config = json.loads((folder / "experiment.json").read_text())
        report = json.loads((folder / "run_report.json").read_text())
        control = json.loads((folder / "control_report.json").read_text())
        require(config["id"] == entry["id"] and config["status"] == report["status"] == "complete",
                entry["id"] + ": status")
        require(report["searches_checked"] == report["searches_total"] == 127600, "Search coverage")
        require(control["control_verified"] and control["sample_searches"] == 448, "Baseline control")
        require(all(report[k] == control[k] for k in identities), "Control/model/source identity")
        require(all(report.get(k) == v for k, v in config["policy"].items()), "Selection policy")
        worker = folder / config["source"]["worker"]
        require(hashlib.sha256(worker.read_bytes()).hexdigest()
                == config["source"]["worker_sha256"] == report["worker_sha256"], "Source snapshot")
        rows = read_csv(folder / "results/question_metrics.csv")
        questions = {(r["agent"], r["qid"]): r for r in rows}
        require(len(rows) == len(questions) == 4980
                and questions.keys() == baseline_questions.keys(), "Question coverage")
        require(sum(int(r["n_searches"]) for r in rows) == 127600, "Search count")
        for key, row in questions.items():
            require(all(row[k] == baseline_questions[key][k]
                        for k in ("n_searches", "empty_reasonings")), "Raw coverage mismatch")
        summary_rows = read_csv(folder / "results/summary_by_agent.csv")
        summary = {r["agent"]: r for r in summary_rows}
        require(len(summary_rows) == len(summary) == 6 and summary.keys() == baseline.keys(),
                "Agent coverage")
        for agent, row in summary.items():
            group = [r for r in rows if r["agent"] == agent]
            require(len(group) == int(row["questions"]) == 830, "Question count")
            require(sum(int(r["n_searches"]) for r in group) == int(row["searches"]), "Agent searches")
            for metric in METRICS:
                values = [float(r[metric]) for r in group if r[metric] != ""]
                require(all(0 <= value <= 1 for value in values), "Metric fraction range")
                close(row[metric], sum(values) / len(values), "Question macro average")
                if agent == "ds4pro":
                    close(row[metric], baseline[agent][metric], "Empty-reasoning control")
        comparisons = read_csv(folder / "results/comparison_by_agent.csv")
        require(len(comparisons) == 24 and {(r["agent"], r["metric"]) for r in comparisons}
                == {(a, m) for a in baseline for m in METRICS}, "Comparison coverage")
        for row in comparisons:
            a, m = row["agent"], row["metric"]
            close(row["baseline"], baseline[a][m], "Comparison baseline")
            close(row["filtered"], summary[a][m], "Comparison filtered")
            close(row["delta_percentage_points"],
                  100 * (float(summary[a][m]) - float(baseline[a][m])), "Comparison delta")
        summaries[entry["id"]] = summary
    groups = {r["directory"]: r for r in catalog["experiment_groups"]}
    require(set(groups) == {"experiment_3_context_filters", "qwen_teacher_drop_stop"}
            and all(r["status"] == "complete" for r in groups.values()), "Completed experiment groups")
    summaries.update(check_context(experiments / "experiment_3_context_filters", baseline_questions, baseline))
    summaries["qwen_teacher_drop_stop"] = check_qwen(experiments / "qwen_teacher_drop_stop", baseline_questions, baseline)
    require(len(summaries) - 1 == catalog["full_evaluation_settings"] == 9, "Full experiment count")
    combined = read_csv(experiments / "comparison_by_agent.csv")
    require(len(combined) == len(summaries) * len(baseline)
            and {(r["experiment_id"], r["agent"]) for r in combined}
            == {(e, a) for e in summaries for a in baseline}, "Combined coverage")
    for row in combined:
        summary = summaries[row["experiment_id"]][row["agent"]]
        for metric in METRICS:
            close(row[metric + "_percent"], 100 * float(summary[metric]), "Combined metric")
            close(row[metric + "_delta_pp"],
                  100 * (float(summary[metric]) - float(baseline[row["agent"]][metric])), "Combined delta")
    means = read_csv(experiments / "comparison_mean.csv")
    require(len(means) == len(summaries) and {r["experiment_id"] for r in means} == summaries.keys(), "Mean coverage")
    for row in means:
        primary = [summaries[row["experiment_id"]][agent] for agent in PRIMARY_AGENTS]
        require(int(row["agents"]) == len(PRIMARY_AGENTS), "Primary mean agent count")
        for metric in METRICS:
            values = [float(r[metric]) for r in primary]
            close(row[metric + "_percent"], 100 * sum(values) / len(values), "Mean metric")
            baseline_primary = [baseline[agent] for agent in PRIMARY_AGENTS]
            baseline_mean = sum(float(r[metric]) for r in baseline_primary) / len(baseline_primary)
            close(row[metric + "_delta_pp"], 100 * (sum(values) / len(values) - baseline_mean), "Mean delta")
    for path in [ROOT / "README.md", *experiments.rglob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not link.startswith(("https://", "http://", "#")):
                require((path.parent / link.split("#", 1)[0]).exists(),
                        f"Broken documentation link in {path}: {link}")
    print("PASS: nine completed filtering settings; 127,600 searches each; source snapshots, controls, "
          "five-agent primary means, baseline deltas, combined tables, and documentation links verified.")


if __name__ == "__main__":
    main()
