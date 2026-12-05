"""Offline CPU fixtures for joint-deletion policy actions and checkpoint selection."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from filtering import lookahead_student as student


def state(question, sentences, action, max_pairs=128):
    indices = list(range(len(sentences)))
    return {"question_id": question, "query_id": question + "_turn1", "query": "query",
            "sentences": sentences, "original_indices": indices,
            "candidate_actions": student.enumerate_actions(indices, max_pairs), "target_action": action}


class JointValidationTests(unittest.TestCase):
    def test_guards_reject_truncated_targets_and_question_overlap_before_loading(self):
        example = state("same", ["alpha", "beta"], 2)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            student.train_lookahead_student([example], [example], "unused", "no-download", None, device="cpu")
        with self.assertRaisesRegex(ValueError, "MPS"):
            student.train_lookahead_student([example], [example], "unused", "no-download", None, device="mps")
        with self.assertRaisesRegex(ValueError, "positive"):
            student.train_lookahead_student([example], [example], "unused", "no-download", None,
                                            max_seconds=0, device="cpu")
        with self.assertRaisesRegex(ValueError, "complete state"):
            student._validate_states([{**example, "budget_exhausted": True}], 128)
        with self.assertRaisesRegex(ValueError, "complete state"):
            student._validate_states([{**example, "candidate_actions": [[0], [1], []]}], 128)


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors")),
                     "Torch, Transformers and Safetensors are needed for CPU fixtures")
class JointTensorTests(unittest.TestCase):
    def feature_model(self, max_pairs=128):
        import torch
        from torch import nn

        class Features(nn.Module):
            config = SimpleNamespace(hidden_size=12)

            def forward(self, features):
                return SimpleNamespace(last_hidden_state=features.unsqueeze(1))

        torch.manual_seed(42)
        return student._wrap_encoder(Features(), max_pairs)

    def fixture(self, folder):
        from filtering import test_context_drop_stop as context_checks

        source, tokenizer, encoder, _, _ = context_checks.ContextTensorTests().fixture(folder)
        train = [state("train1", ["alpha", "beta"], 2), state("train2", ["beta", "alpha"], 3)]
        dev = [state("dev1", ["alpha", "beta"], 3)]
        return source, tokenizer, encoder, train, dev

    def test_pair_interaction_gradients_padding_and_permutation_symmetry(self):
        import torch
        from torch.nn import functional as F

        model = self.feature_model()
        model.eval()
        features = torch.randn((4, 12), requires_grad=True)
        candidates = [student.enumerate_actions(list(range(count))) for count in [3, 0, 1]]
        logits = model({"features": features}, [3, 0, 1], candidates)
        self.assertEqual(tuple(logits.shape), (3, 7))
        self.assertTrue(torch.isneginf(logits[1, 1:]).all())
        self.assertTrue(torch.isneginf(logits[2, 2:]).all())
        F.cross_entropy(logits, torch.tensor([3, 0, 1])).backward()
        self.assertGreater(float(model.pair_head[0].weight.grad.norm()), 0)
        self.assertGreater(float(model.context_attention.in_proj_weight.grad.norm()), 0)
        self.assertTrue(torch.isfinite(features.grad).all())
        with torch.inference_mode():
            one = model({"features": features[:2]}, [2], [student.enumerate_actions([0, 1])])
            swapped = model({"features": features[:2].flip(0)}, [2], [student.enumerate_actions([0, 1])])
        self.assertTrue(torch.allclose(one[0, 2], swapped[0, 2], atol=1e-6))
        singles = self.feature_model(0)
        self.assertEqual(tuple(singles({"features": features[:2]}, [2], [student.enumerate_actions([0, 1], 0)]).shape),
                         (1, 3))

    def test_checkpoint_roundtrip_preserves_pair_head_and_candidate_cap(self):
        import torch

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, tokenizer, encoder, train, _ = self.fixture(folder)
            model = student._wrap_encoder(encoder, 128).eval()
            with torch.inference_mode():
                expected = student._encode(model, tokenizer, train, "cpu")
            checkpoint = folder / "checkpoint"
            student.save_filter(model, tokenizer, checkpoint, source, None)
            loaded, tokenizer2 = student.load_filter(checkpoint, "cpu")
            with torch.inference_mode():
                actual = student._encode(loaded, tokenizer2, train, "cpu")
            self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(loaded.max_pairs, 128)
            config_path = checkpoint / "filter_config.json"
            config = json.loads(config_path.read_text())
            config["candidate_order"] = "teacher-prioritized-pairs"
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "different"):
                student.load_filter(checkpoint, "cpu")

    def test_inference_removes_pair_directly_then_stops_on_a_tie(self):
        import torch

        model = self.feature_model()
        observed = []

        def encode(model, tokenizer, states, device):
            original = states[0]["original_indices"]
            observed.append(list(original))
            candidates = student.enumerate_actions(original, model.max_pairs)
            logits = torch.zeros((1, len(candidates)))
            if len(original) == 3:
                logits[0, candidates.index([0, 2])] = 2
            return logits

        with patch.object(student, "_encode", side_effect=encode):
            result = student.select_sentences(model, None, "query", ["alpha", "beta", "gamma"], "cpu")
        self.assertEqual(observed, [[0, 1, 2], [1]])
        self.assertEqual(result["retained_indices"], [1])
        self.assertEqual(result["actions"], [{"action": "DROP_PAIR", "original_indices": [0, 2]},
                                              {"action": "STOP"}])

    def test_real_training_updates_pair_head_and_reloads_best_epoch(self):
        import torch

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, _, _, train, dev = self.fixture(folder)
            evaluate, save, load = student.action_metrics, student.save_filter, student.load_filter
            dev_losses = iter([1.0, 0.8, 0.6, 0.7, 0.7, 0.8, 0.6])
            saved, loaded, callbacks = [], [], []

            def controlled_metrics(model, tokenizer, states, device):
                result = evaluate(model, tokenizer, states, device)
                if states is dev:
                    result["loss"] = next(dev_losses)
                return result

            def capture_save(model, tokenizer, path, *args):
                saved.append({key: value.detach().clone() for key, value in model.state_dict().items()})
                return save(model, tokenizer, path, *args)

            def capture_load(path, device):
                model, tokenizer = load(path, device)
                loaded.append({key: value.detach().clone() for key, value in model.state_dict().items()})
                return model, tokenizer

            with patch.object(student, "action_metrics", side_effect=controlled_metrics), \
                    patch.object(student, "save_filter", side_effect=capture_save), \
                    patch.object(student, "load_filter", side_effect=capture_load), \
                    contextlib.redirect_stdout(io.StringIO()):
                report = student.train_lookahead_student(train, dev, folder / "output", source, None,
                                                         max_epochs=10, on_epoch=callbacks.append, device="cpu")
            self.assertEqual(report["actual_epochs"], 5)
            self.assertEqual(report["best_epoch"], 2)
            self.assertTrue(report["stopped_early"])
            self.assertFalse(report["time_limit_reached"])
            self.assertEqual(report["skipped_updates"], 0)
            self.assertGreater(report["first_gradient_norm"], 0)
            self.assertTrue(any(not torch.equal(saved[0][key], saved[-1][key])
                                for key in saved[0] if key.startswith("pair_head.")))
            self.assertTrue(all(torch.equal(loaded[0][key], value) for key, value in saved[-1].items()))
            self.assertEqual([row["bad_epochs"] for row in callbacks], [0, 0, 1, 2, 3])
            self.assertEqual(report, json.loads((folder / "output" / "training_metrics.json").read_text()))

    def test_deadline_discards_partial_epoch_and_reloads_evaluated_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, _, _, _, dev = self.fixture(folder)
            train = [state("train" + str(index), ["alpha", "beta"], 2) for index in range(5)]
            evaluate = student.action_metrics
            dev_losses = iter([1.0, 0.8, 0.8])

            def controlled_metrics(model, tokenizer, states, device):
                result = evaluate(model, tokenizer, states, device)
                if states is dev:
                    result["loss"] = next(dev_losses)
                return result

            with patch.object(student, "action_metrics", side_effect=controlled_metrics) as metrics, \
                    patch.object(student.time, "monotonic", side_effect=[0, 0, 0, 0, 6, 6]), \
                    contextlib.redirect_stdout(io.StringIO()):
                report = student.train_lookahead_student(train, dev, folder / "output", source, None,
                                                         max_epochs=10, max_seconds=5, device="cpu")
            self.assertEqual(report["stop_reason"], "time_limit")
            self.assertTrue(report["time_limit_reached"])
            self.assertEqual(report["actual_epochs"], 1)
            self.assertEqual(report["best_epoch"], 1)
            self.assertEqual(report["optimizer_updates"], 3)
            self.assertEqual(report["partial_epoch"], {"epoch": 2, "completed_states": 4,
                                                       "completed_optimizer_updates": 1,
                                                       "evaluated": False, "selected": False})
            self.assertEqual(metrics.call_count, 6)
            self.assertEqual(report["final_dev"]["loss"], 0.8)

    def test_full_training_has_no_time_cutoff_and_selects_a_trained_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, _, _, train, dev = self.fixture(folder)
            evaluate = student.action_metrics

            def initial_better_than_training(model, tokenizer, states, device):
                result = evaluate(model, tokenizer, states, device)
                if states is dev:
                    result["loss"] = 100.0
                return result

            with patch.object(student, "action_metrics", side_effect=initial_better_than_training), \
                    contextlib.redirect_stdout(io.StringIO()):
                report = student.train_lookahead_student(train, dev, folder / "output", source, None,
                                                         max_epochs=2, patience=3, max_seconds=None, device="cpu")
            self.assertEqual(report["actual_epochs"], 2)
            self.assertEqual(report["best_epoch"], 1)
            self.assertTrue(report["selected_checkpoint_trained"])
            self.assertFalse(report["time_limit_reached"])
            self.assertIsNone(report["time_limit_seconds"])
            self.assertEqual(report["checkpoint_candidates"], "Fully completed training epochs")


if __name__ == "__main__":
    unittest.main()
