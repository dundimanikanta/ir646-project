"""Reproduce batch-sensitive score drift and recover strictly verified controls."""
import copy
import unittest

from filtering.context_v2_control_alignment import align_control_batches


def score_batch(steps):
    # The same search has slightly different floating-point scores when batched
    # with different neighbors, while document ranks remain unchanged.
    shift = sum(int(step["step_id"][1:]) for step in steps) * 0.0001
    ids = [step["step_id"] for step in steps]
    return {"step_ids": ids,
            "results": {sid: [{"docid": "doc" + str(i), "score": 0.9 - i * 0.01 + shift}
                              for i in range(10)] for sid in ids},
            "clipped_by_step": {sid: int(sid[1:]) % 3 == 0 for sid in ids}}


def strict_check(fresh, expected):
    if fresh["step_ids"] != expected["step_ids"]:
        raise ValueError("Control step order differs")
    for sid in fresh["step_ids"]:
        actual, reference = fresh["results"][sid], expected["results"][sid]
        if [hit["docid"] for hit in actual] != [hit["docid"] for hit in reference]:
            raise ValueError("Control ranking differs")
        if any(abs(a["score"] - b["score"]) > 1e-4 for a, b in zip(actual, reference, strict=True)):
            raise ValueError("Control scores differ")


def fixture():
    original = [{"step_id": "s" + str(i)} for i in range(12)]
    batches = {start: original[start:start + 4] for start in range(0, 12, 4)}
    selected = [{**step, "_raw_batch_start": i // 4 * 4} for i, step in enumerate(original) if 2 <= i < 10]
    saved = {start: score_batch(steps) for start, steps in batches.items()}
    return selected, batches, saved


class ControlAlignmentTests(unittest.TestCase):
    def test_selected_agent_batching_reproduces_the_strict_score_failure(self):
        selected, _, saved = fixture()
        fresh = score_batch(selected[:4])
        expected = {"step_ids": fresh["step_ids"], "results": {
            step["step_id"]: saved[step["_raw_batch_start"]]["results"][step["step_id"]]
            for step in selected[:4]}}
        self.assertEqual([h["docid"] for h in fresh["results"]["s2"]],
                         [h["docid"] for h in expected["results"]["s2"]])
        with self.assertRaisesRegex(ValueError, "Control scores differ"):
            strict_check(fresh, expected)

    def test_global_alignment_recovers_cross_boundary_controls_and_deduplicates_work(self):
        selected, batches, saved = fixture()
        before = copy.deepcopy((selected, batches, saved))
        scored, checked = [], []

        def score(start, steps):
            scored.append(start)
            return score_batch(steps)

        def check(start, fresh):
            strict_check(fresh, saved[start])
            checked.append(start)

        controls = align_control_batches(selected, [0, 4], batches, score, check, batch_size=4)
        self.assertEqual(scored, [0, 4, 8])  # Original batch 4 contributes to both selected chunks.
        self.assertEqual(checked, scored)
        self.assertEqual(controls[0]["step_ids"], ["s2", "s3", "s4", "s5"])
        self.assertEqual(controls[4]["step_ids"], ["s6", "s7", "s8", "s9"])
        self.assertEqual(controls[0]["clipped_reasonings"], 1)
        self.assertEqual(controls[4]["clipped_reasonings"], 2)
        for start, control in controls.items():
            for step in selected[start:start + 4]:
                self.assertEqual(control["results"][step["step_id"]],
                                 saved[step["_raw_batch_start"]]["results"][step["step_id"]])
        self.assertEqual((selected, batches, saved), before)

    def test_a_failed_original_control_aborts_without_publishing_selected_controls(self):
        selected, batches, saved = fixture()
        checked = []

        def score(start, steps):
            result = score_batch(steps)
            if start == 4:
                result["results"]["s4"][0]["score"] += 0.1
            return result

        def check(start, fresh):
            checked.append(start)
            strict_check(fresh, saved[start])

        result = None
        with self.assertRaisesRegex(ValueError, "Control scores differ"):
            result = align_control_batches(selected, [0, 4], batches, score, check, batch_size=4)
        self.assertIsNone(result)
        self.assertEqual(checked, [0, 4])

    def test_missing_original_search_step_is_rejected_before_any_scoring(self):
        selected, batches, _ = fixture()
        batches[0] = batches[0][:-1]
        with self.assertRaisesRegex(ValueError, "missing from its original batch"):
            align_control_batches(selected, [0], batches,
                                  lambda *_: self.fail("Scoring must not start"), lambda *_: None,
                                  batch_size=4)

    def test_fresh_result_coverage_and_clip_flags_must_match_the_original_batch(self):
        selected, batches, _ = fixture()

        def invalid_score(start, steps):
            fresh = score_batch(steps)
            fresh["clipped_by_step"].pop(fresh["step_ids"][0])
            return fresh

        with self.assertRaisesRegex(ValueError, "exact ordered steps"):
            align_control_batches(selected, [0], batches, invalid_score,
                                  lambda *_: self.fail("Malformed fresh results must not be accepted"), batch_size=4)


if __name__ == "__main__":
    unittest.main()
