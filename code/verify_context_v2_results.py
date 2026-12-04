"""Verify Experiment 3's committed results without GPU or Modal access."""
from __future__ import annotations

import argparse
import hashlib
import json

from verify_published_experiments import ROOT, METRICS, close, read_csv, require

FAMILY = ROOT / "experiments/experiment_3_context_filters"
AGENTS = ("tongyi-dr", "gpt-oss-120b-high")
VARIANTS = ("bce", "pairwise", "hybrid")


def read_json(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-weights", action="store_true",
                        help="Also check the separately supplied local checkpoint files")
    args = parser.parse_args()
    baseline_questions = {(r["agent"], r["qid"]): r
                          for r in read_csv(ROOT / "results/question_metrics.csv") if r["agent"] in AGENTS}
    baseline = {r["agent"]: r for r in read_csv(ROOT / "results/summary_by_agent.csv") if r["agent"] in AGENTS}
    require(len(baseline_questions) == 1660 and sum(int(r["searches"]) for r in baseline.values()) == 46739,
            "Selected baseline coverage")
    require({(r["agent"], r["qid"]): r for r in read_csv(FAMILY / "baseline_question_metrics.csv")}
            == baseline_questions, "Copied baseline questions")
    require({r["agent"]: r for r in read_csv(FAMILY / "baseline_summary_by_agent.csv")} == baseline,
            "Copied baseline summary")
    pipeline = read_json(FAMILY / "pipeline_report.json")
    require(pipeline["status"] == "complete" and pipeline["stage"] == "all_complete", "Pipeline completion")
    require(pipeline["selected_agents"] == list(AGENTS), "Pipeline cohort")
    identities = ("run_id", "adapter", "index", "steps", "classifier_id", "worker_sha256",
                  "variant", "filter_config", "selected_agents", "cohort_id")
    summaries = {"Baseline4": baseline}
    shared = None
    for variant in VARIANTS:
        folder = FAMILY / variant
        config = read_json(folder / "experiment.json")
        report = read_json(folder / "run_report.json")
        complete = read_json(folder / "results/complete.json")
        control = read_json(folder / "control_report.json")
        sample = read_json(folder / "sample_report.json")
        require(config["status"] == report["status"] == complete["status"] == "complete", "Variant completion")
        require(report == complete == pipeline["variants"][variant]["full"], "Completion report copies")
        require(report["searches_checked"] == report["searches_total"] == 46739 and report["keep_percent"] == 50,
                "Search coverage and policy")
        require(report["selected_agents"] == list(AGENTS) and report["variant"] == variant, "Variant cohort")
        require(control["status"] == sample["status"] == "sample_complete" and control["control_verified"],
                "Passing control and sample")
        require(control["keep_percent"] == 100 and sample["keep_percent"] == 50, "Control/sample policy")
        require(all(report[k] == control[k] == sample[k] for k in identities), "Stage identities")
        require(report["filter_config"] == config["filter_config"], "Saved filter configuration")
        training = read_json(folder / "training_metrics.json")
        require(training["best_epoch"] == config["filter_config"]["best_epoch"], "Selected training epoch")
        require(config["filter_config"]["context_mode"] == "prev_pos"
                and config["filter_config"]["max_length"] == 384
                and config["filter_config"]["loss_type"] == variant, "Context format")
        source = FAMILY / "source/modal_filtering_context_v2.py"
        require(hashlib.sha256(source.read_bytes()).hexdigest() == report["worker_sha256"]
                == config["worker_sha256"] == pipeline["worker_sha256"], "Archived source identity")
        checkpoint = config["checkpoint_files_sha256"]
        bundle = hashlib.sha256(json.dumps(checkpoint, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
        require(bundle == report["classifier_id"], "Checkpoint bundle identity")
        if args.check_weights:
            for name, expected in checkpoint.items():
                path = ROOT / config["checkpoint_directory"] / name
                require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                        "Missing or changed checkpoint: " + str(path))
        current = {k: report[k] for k in ("run_id", "adapter", "index", "steps", "selected_agents", "cohort_id")}
        require(shared is None or shared == current, "Shared retrieval setup")
        shared = current
        rows = read_csv(folder / "results/question_metrics.csv")
        questions = {(r["agent"], r["qid"]): r for r in rows}
        require(len(rows) == len(questions) == 1660 and questions.keys() == baseline_questions.keys(), "Question coverage")
        for key, row in questions.items():
            require(all(row[k] == baseline_questions[key][k] for k in ("n_searches", "empty_reasonings")),
                    "Recorded trajectory coverage")
        summary_rows = read_csv(folder / "results/summary_by_agent.csv")
        summary = {r["agent"]: r for r in summary_rows}
        require(len(summary_rows) == len(summary) == 2 and set(summary) == set(AGENTS), "Summary cohort")
        for agent, row in summary.items():
            group = [r for r in rows if r["agent"] == agent]
            require(len(group) == int(row["questions"]) == 830, "Questions per agent")
            require(sum(int(r["n_searches"]) for r in group) == int(row["searches"]) == int(baseline[agent]["searches"]),
                    "Searches per agent")
            for metric in METRICS:
                values = [float(r[metric]) for r in group if r[metric] != ""]
                require(all(0 <= value <= 1 for value in values), "Metric range")
                close(row[metric], sum(values) / len(values), "Question macro average")
        comparisons = read_csv(folder / "results/comparison_by_agent.csv")
        require(len(comparisons) == 8 and {(r["agent"], r["metric"]) for r in comparisons}
                == {(a, m) for a in AGENTS for m in METRICS}, "Comparison coverage")
        for row in comparisons:
            a, m = row["agent"], row["metric"]
            close(row["baseline"], baseline[a][m], "Baseline value")
            close(row["filtered"], summary[a][m], "Filtered value")
            close(row["delta_percentage_points"], 100 * (float(summary[a][m]) - float(baseline[a][m])), "Delta")
        retention = read_json(folder / "results/retention.json")
        require(retention == report["retention"] and retention["newly_empty_steps"] == 0, "Retention report")
        close(retention["kept_fraction"], retention["retained_sentences"] / retention["original_sentences"], "Retention fraction")
        summaries["Context " + variant] = summary
    combined = read_csv(FAMILY / "comparison_by_agent.csv")
    require(len(combined) == 8 and {(r["setting"], r["agent"]) for r in combined}
            == {(s, a) for s in summaries for a in AGENTS}, "Combined coverage")
    for row in combined:
        for metric in METRICS:
            actual = float(summaries[row["setting"]][row["agent"]][metric])
            close(row[metric], 100 * actual, "Combined percentage")
            close(row[metric + "_delta_pp"], 100 * (actual - float(baseline[row["agent"]][metric])), "Combined delta")
    means = read_csv(FAMILY / "comparison_mean.csv")
    require(len(means) == 4 and {r["setting"] for r in means} == set(summaries), "Mean coverage")
    for row in means:
        for metric in METRICS:
            values = [float(r[metric]) for r in summaries[row["setting"]].values()]
            close(row[metric], 100 * sum(values) / len(values), "Two-agent mean")
    print("PASS: Experiment 3; all three filters, 46,739 searches and 1,660 rows each; controls, source/checkpoint identities, metrics, and comparisons verified.")


if __name__ == "__main__":
    main()
