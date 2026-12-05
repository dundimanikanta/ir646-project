"""Offline CPU checks for cross-sentence DROP context and unchanged STOP inputs."""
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

from filtering import context_drop_stop as context


def state(question, sentences, action):
    return {"question_id": question, "query_id": question + "_turn1", "query": "query",
            "sentences": sentences, "target_action": action}


class ContextValidationTests(unittest.TestCase):
    def test_training_guards_before_model_loading(self):
        example = state("same", ["alpha"], 0)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            context.train_context_student([example], [example], "unused", "no-download", None, device="cpu")
        with self.assertRaisesRegex(ValueError, "MPS"):
            context.train_context_student([example], [example], "unused", "no-download", None, device="mps")
        with self.assertRaisesRegex(ValueError, "positive"):
            context.train_context_student([example], [example], "unused", "no-download", None,
                                          max_epochs=0, device="cpu")


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors")),
                     "Torch, Transformers and Safetensors are needed for CPU fixtures")
class ContextTensorTests(unittest.TestCase):
    def feature_model(self):
        import torch
        from torch import nn

        class Features(nn.Module):
            config = SimpleNamespace(hidden_size=12)

            def forward(self, features):
                return SimpleNamespace(last_hidden_state=features.unsqueeze(1))

        torch.manual_seed(42)
        return context._wrap_encoder(Features()), Features

    def test_other_sentences_change_drop_without_cross_state_leakage(self):
        import torch

        model, _ = self.feature_model()
        model.eval()
        with torch.no_grad():
            eye = torch.eye(12)
            model.context_attention.in_proj_weight.copy_(torch.cat((eye, eye, eye)))
            model.context_attention.in_proj_bias.zero_()
            model.context_attention.out_proj.weight.copy_(eye)
            model.context_attention.out_proj.bias.zero_()
            model.drop_head.weight.zero_()
            model.drop_head.weight[0, 0] = 1
            model.drop_head.bias.zero_()
        features = torch.zeros((3, 12))
        features[0, 0], features[1, 1], features[2, 4] = 1, 1, 2
        baseline = model({"features": features}, [2, 1])
        changed = features.clone()
        changed[1, 2] = 3
        result = model({"features": changed}, [2, 1])
        self.assertFalse(torch.allclose(baseline[0, 0], result[0, 0]))
        self.assertTrue(torch.equal(baseline[1], result[1]))
        # The STOP logit cannot change when only attention parameters change.
        with torch.no_grad():
            model.context_attention.out_proj.weight.zero_()
        attention_changed = model({"features": features}, [2, 1])
        self.assertTrue(torch.equal(baseline[0, 2], attention_changed[0, 2]))
        self.assertTrue(torch.equal(baseline[1, 1], attention_changed[1, 1]))

    def test_original_head_initialization_and_raw_stop_are_preserved(self):
        import torch
        from filtering.drop_stop_student import _wrap_encoder as original_wrap

        model, encoder_type = self.feature_model()
        torch.manual_seed(42)
        original = original_wrap(encoder_type())
        self.assertTrue(torch.equal(model.drop_head.weight, original.drop_head.weight))
        self.assertTrue(torch.equal(model.stop_head.weight, original.stop_head.weight))
        features = torch.arange(36, dtype=torch.float32).reshape(3, 12) / 10
        old, new = original({"features": features}, [2, 1]), model({"features": features}, [2, 1])
        self.assertTrue(torch.equal(old[0, 2], new[0, 2]))
        self.assertTrue(torch.equal(old[1, 1], new[1, 1]))

    def test_empty_variable_states_mask_padding_and_backpropagate(self):
        import torch
        from torch.nn import functional as F

        model, _ = self.feature_model()
        features = torch.randn((3, 12), requires_grad=True)
        logits = model({"features": features}, [2, 0, 1])
        self.assertEqual(tuple(logits.shape), (3, 3))
        self.assertTrue(torch.isneginf(logits[1, 1:]).all())
        self.assertTrue(torch.isneginf(logits[2, 2]))
        F.cross_entropy(logits, torch.tensor([0, 0, 1])).backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertGreater(float(model.context_attention.in_proj_weight.grad.norm()), 0)
        empty = model(None, [0])
        self.assertEqual(tuple(empty.shape), (1, 1))
        self.assertTrue(torch.isfinite(empty).all())

    def fixture(self, folder):
        import torch
        from transformers import BertConfig, BertModel, BertTokenizerFast

        torch.set_num_threads(2)
        source = folder / "source"
        source.mkdir()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "alpha", "beta",
                 "previous", "target", "current", "step", "start", "[", "]", ":", "/", "1", "2"]
        (source / "vocab.txt").write_text("\n".join(vocab) + "\n")
        tokenizer = BertTokenizerFast(vocab_file=str(source / "vocab.txt"), model_max_length=512)
        tokenizer.save_pretrained(source)
        torch.manual_seed(1)
        encoder = BertModel(BertConfig(vocab_size=len(tokenizer), hidden_size=12,
                                      num_hidden_layers=1, num_attention_heads=3, intermediate_size=24,
                                      hidden_dropout_prob=0, attention_probs_dropout_prob=0))
        encoder.save_pretrained(source)
        train = [state("train1", ["alpha", "beta"], 0), state("train2", ["beta", "alpha"], 2)]
        dev = [state("dev1", ["alpha", "beta"], 2)]
        return source, tokenizer, encoder, train, dev

    def test_context_checkpoint_roundtrip_and_architecture_guard(self):
        import torch

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, tokenizer, encoder, train, _ = self.fixture(folder)
            model = context._wrap_encoder(encoder).eval()
            with torch.inference_mode():
                expected = context._encode(model, tokenizer, train, "cpu")
            context.save_filter(model, tokenizer, folder / "checkpoint", source, None)
            reloaded, tokenizer2 = context.load_filter(folder / "checkpoint", "cpu")
            with torch.inference_mode():
                actual = context._encode(reloaded, tokenizer2, train, "cpu")
            self.assertTrue(torch.equal(expected, actual))
            config_path = folder / "checkpoint" / "filter_config.json"
            config = json.loads(config_path.read_text())
            self.assertEqual(config["architecture"], context.ARCHITECTURE)
            self.assertEqual(config["stop_pooling"], context.STOP_POOLING)
            config["architecture"] = "minilm_drop_stop_v1"
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "different"):
                context.load_filter(folder / "checkpoint", "cpu")

    def test_real_optimizer_updates_and_development_early_stopping_reload(self):
        import torch

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source, _, _, train, dev = self.fixture(folder)
            evaluate, save, load = context.action_metrics, context.save_filter, context.load_filter
            dev_losses = iter([1.0, 0.8, 0.6, 0.7, 0.7, 0.8, 0.6])
            saved, loaded, callbacks = [], [], []

            def controlled_metrics(model, tokenizer, states, device):
                result = evaluate(model, tokenizer, states, device)
                if states is dev:
                    result["loss"] = next(dev_losses)
                return result

            def capture_save(model, tokenizer, path, *args):
                saved.append({name: value.detach().clone() for name, value in model.state_dict().items()})
                return save(model, tokenizer, path, *args)

            def capture_load(path, device):
                model, tokenizer = load(path, device)
                loaded.append({name: value.detach().clone() for name, value in model.state_dict().items()})
                return model, tokenizer

            with patch.object(context, "action_metrics", side_effect=controlled_metrics), \
                    patch.object(context, "save_filter", side_effect=capture_save), \
                    patch.object(context, "load_filter", side_effect=capture_load), \
                    contextlib.redirect_stdout(io.StringIO()):
                report = context.train_context_student(train, dev, folder / "output", source, None,
                                                       max_epochs=10, on_epoch=callbacks.append, device="cpu")
            self.assertTrue(report["stopped_early"])
            self.assertEqual(report["actual_epochs"], 5)
            self.assertEqual(report["best_epoch"], 2)
            self.assertEqual(report["best_dev_action_loss"], 0.6)
            self.assertGreater(report["first_gradient_norm"], 0)
            self.assertGreater(report["optimizer_updates"], 0)
            self.assertEqual(report["skipped_updates"], 0)
            self.assertEqual(len(saved), 2)
            self.assertEqual(len(loaded), 1)
            self.assertTrue(all(torch.equal(loaded[0][key], value) for key, value in saved[-1].items()))
            self.assertTrue(any(not torch.equal(saved[0][key], saved[1][key]) for key in saved[0]
                                if key.startswith("context_attention.")))
            self.assertEqual([row["bad_epochs"] for row in callbacks], [0, 0, 1, 2, 3])
            self.assertEqual(report["architecture"], context.ARCHITECTURE)
            self.assertEqual(report, json.loads((folder / "output" / "training_metrics.json").read_text()))


if __name__ == "__main__":
    unittest.main()
