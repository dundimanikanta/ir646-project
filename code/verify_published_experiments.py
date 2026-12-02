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


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def require(value, label):
    if not value:
        raise ValueError(label)


def close(actual, expected, label):
    require(math.isfinite(float(actual)) and math.isclose(float(actual), float(expected),
            rel_tol=1e-10, abs_tol=1e-10), label)


def main():
    experiments = ROOT / "experiments"
    index = json.loads((experiments / "index.json").read_text())["experiments"]
    require(len(index) == 4, "Expected four completed filtering variants")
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
    combined = read_csv(experiments / "comparison_by_agent.csv")
    require(len(combined) == 30
            and {(r["experiment_id"], r["agent"]) for r in combined}
            == {(e, a) for e in summaries for a in baseline}, "Combined coverage")
    for row in combined:
        summary = summaries[row["experiment_id"]][row["agent"]]
        for metric in METRICS:
            close(row[metric + "_percent"], 100 * float(summary[metric]), "Combined metric")
            close(row[metric + "_delta_pp"],
                  100 * (float(summary[metric]) - float(baseline[row["agent"]][metric])), "Combined delta")
    means = read_csv(experiments / "comparison_mean.csv")
    require(len(means) == 5 and {r["experiment_id"] for r in means} == summaries.keys(), "Mean coverage")
    for row in means:
        for metric in METRICS:
            values = [float(r[metric]) for r in summaries[row["experiment_id"]].values()]
            close(row[metric + "_percent"], 100 * sum(values) / len(values), "Mean metric")
    for path in [ROOT / "README.md", *experiments.rglob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not link.startswith(("https://", "http://", "#")):
                require((path.parent / link.split("#", 1)[0]).exists(),
                        f"Broken documentation link in {path}: {link}")
    print("PASS: four completed experiments; 127,600 searches each; source snapshots, controls, "
          "question averages, baseline deltas, combined tables, and documentation links verified.")


if __name__ == "__main__":
    main()
