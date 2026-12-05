"""CPU-only fixtures for preserving and combining complete disjoint agent cohorts."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import merge_context_v2_extension as merge


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fixture(root):
    family = root / "experiments/experiment_3_context_filters"
    source = family / "source/modal_filtering_context_v2.py"
    source.parent.mkdir(parents=True)
    source.write_text("# frozen evaluation worker fixture\n")
    source_sha = merge.digest(source)
    baseline = [{"agent": agent, "qid": str(qid), "n_searches": "1", "empty_reasonings": "0",
                 **{metric: "0.5" for metric in merge.METRICS}}
                for agent in merge.AGENTS for qid in range(2)]
    merge.write_csv(root / "results/question_metrics.csv", baseline)
    for variant in merge.VARIANTS:
        model_root = root / "model/sentence_filter_context_v2" / variant
        model_root.mkdir(parents=True)
        checkpoint = {}
        for name, data in {"model.safetensors": (variant + " fixture weights").encode(),
                           "config.json": b'{"hidden_size": 12}'}.items():
            path = model_root / name
            path.write_bytes(data)
            checkpoint[name] = merge.digest(path)
        identity = hashlib.sha256(json.dumps(checkpoint, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
        config = {"checkpoint_files_sha256": checkpoint,
                  "checkpoint_directory": "model/sentence_filter_context_v2/" + variant,
                  "worker_sha256": source_sha, "filter_config": {"loss_type": variant, "max_length": 384}}
        write_json(family / variant / "experiment.json", config)
        for agents, folder, value, cohort in [(merge.AGENTS[:2], family / variant, 0.4, "old-two"),
                                              (merge.AGENTS[2:], family / "remaining_agents" / variant,
                                               0.3, "new-four")]:
            questions = [{**row, **{metric: str(value) for metric in merge.METRICS}}
                         for row in baseline if row["agent"] in agents]
            summary = [{"agent": agent, "questions": 2, "searches": 2,
                        **{metric: value for metric in merge.METRICS}} for agent in agents]
            baseline_summary = [{**row, **{metric: 0.5 for metric in merge.METRICS}} for row in summary]
            report = {"run_id": "baseline4", "adapter": "fixed-adapter", "index": "fixed-index",
                      "steps": "fixed-replay", "classifier_id": identity, "worker_sha256": source_sha,
                      "variant": variant, "filter_config": config["filter_config"], "keep_percent": 50,
                      "selected_agents": list(agents), "cohort_id": cohort, "status": "complete",
                      "searches_checked": len(questions), "searches_total": len(questions),
                      "summary": summary, "baseline_summary": baseline_summary}
            write_json(folder / "run_report.json", report)
            write_json(folder / "results/complete.json", report)
            write_json(folder / "control_report.json", {**report, "keep_percent": 100,
                                                         "status": "sample_complete", "control_verified": True})
            merge.write_csv(folder / "results/question_metrics.csv", questions)
            merge.write_csv(folder / "results/summary_by_agent.csv", summary)
    return family


class ExtensionMergeTests(unittest.TestCase):
    def run_merge(self, family, **kwargs):
        return merge.merge_experiment(family, expected_questions=2, expected_total_searches=12, **kwargs)

    def test_combines_six_agents_and_percentages_without_editing_source_cohorts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            family = fixture(root)
            before = {p: p.read_bytes() for p in family.rglob("*") if p.is_file()}
            result = self.run_merge(family)
            self.assertEqual(result["question_agent_rows_per_filter"], 12)
            self.assertEqual(result["searches_per_filter"], 12)
            for variant in merge.VARIANTS:
                questions = merge.read_csv(family / "all_agents" / variant / "results/question_metrics.csv")
                self.assertEqual(len(questions), 12)
                self.assertEqual({row["agent"] for row in questions}, set(merge.AGENTS))
                report = merge.read_json(family / "all_agents" / variant / "merge_report.json")
                self.assertEqual(report["source_cohorts"], ["old-two", "new-four"])
            rows = merge.read_csv(family / "all_agents/comparison_by_agent.csv")
            self.assertEqual(len(rows), 24)
            self.assertEqual(float(rows[0]["evidence_recall_5"]), 50.0)
            filtered = next(row for row in rows if row["agent"] == "glm51" and row["setting"] == "Context bce")
            self.assertEqual(float(filtered["evidence_recall_5"]), 30.0)
            self.assertEqual(float(filtered["evidence_recall_5_delta_pp"]), -20.0)
            means = merge.read_csv(family / "all_agents/comparison_mean.csv")
            value = next(row for row in means if row["setting"] == "Context bce")
            self.assertAlmostEqual(float(value["evidence_recall_5"]), 100 / 3)
            self.assertTrue(all(p.read_bytes() == data for p, data in before.items()))

    def test_missing_or_partial_extension_never_publishes_combined_results(self):
        with tempfile.TemporaryDirectory() as temp:
            family = fixture(Path(temp))
            path = family / "remaining_agents/bce/run_report.json"
            report = merge.read_json(path)
            report["status"] = "paused_at_time_limit"
            write_json(path, report)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.run_merge(family)
            self.assertFalse((family / "all_agents").exists())
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Missing completed result"):
                self.run_merge(family)

    def test_identity_changes_and_duplicate_questions_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            family = fixture(Path(temp))
            folder = family / "remaining_agents/bce"
            for name in ["run_report.json", "results/complete.json", "control_report.json"]:
                path = folder / name
                data = merge.read_json(path)
                data["classifier_id"] = "other-filter"
                write_json(path, data)
            with self.assertRaisesRegex(ValueError, "different experiment identities"):
                self.run_merge(family)
            self.assertFalse((family / "all_agents").exists())
        with tempfile.TemporaryDirectory() as temp:
            family = fixture(Path(temp))
            path = family / "remaining_agents/bce/results/question_metrics.csv"
            questions = merge.read_csv(path)
            questions[1] = dict(questions[0])
            merge.write_csv(path, questions)
            with self.assertRaisesRegex(ValueError, "duplicated"):
                self.run_merge(family)
            self.assertFalse((family / "all_agents").exists())

    def test_changed_weights_or_summary_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            family = fixture(root)
            (root / "model/sentence_filter_context_v2/bce/model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed checkpoint"):
                self.run_merge(family)
        with tempfile.TemporaryDirectory() as temp:
            family = fixture(Path(temp))
            path = family / "remaining_agents/bce/results/summary_by_agent.csv"
            rows = merge.read_csv(path)
            rows[0]["evidence_recall_5"] = "0.9"
            merge.write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                self.run_merge(family)

    def test_cloud_checkpoint_and_baseline_paths_are_supported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            family = fixture(root)
            result = self.run_merge(family, baseline_questions_path=root / "results/question_metrics.csv",
                                    checkpoint_root=root / "model/sentence_filter_context_v2")
            self.assertEqual(result["status"], "complete")


if __name__ == "__main__":
    unittest.main()
