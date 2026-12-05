"""Context MiniLM policy with single deletion, joint deletion, and learned STOP actions."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path

from filtering.context_drop_stop import CONTEXT_DROPOUT, CONTEXT_HEADS, MAX_LENGTH, STOP_POOLING
from filtering.drop_stop_student import format_sentence_input
from filtering.lookahead_teacher import enumerate_actions

ARCHITECTURE = "minilm_context_single_pair_stop_v1"
CANDIDATE_ORDER = "singles_then_current_distance_pairs_then_STOP"


def _wrap_encoder(encoder, max_pairs=128):
    import torch
    from torch import nn

    if type(max_pairs) is not int or max_pairs < 0:
        raise ValueError("max_pairs must be a nonnegative integer")

    class JointDropStopStudent(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.max_pairs = max_pairs
            hidden = encoder.config.hidden_size
            self.drop_head = nn.Linear(hidden, 1)
            self.stop_head = nn.Linear(2 * hidden + 1, 1)
            self.context_attention = nn.MultiheadAttention(
                hidden, CONTEXT_HEADS, dropout=CONTEXT_DROPOUT, batch_first=True)
            self.context_norm = nn.LayerNorm(hidden)
            # Symmetric interactions distinguish a useful pair from either single deletion.
            self.pair_head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

        def forward(self, encoded, counts, actions):
            features = (self.encoder(**encoded).last_hidden_state[:, 0] if sum(counts)
                        else self.drop_head.weight.new_empty((0, self.drop_head.in_features)))
            rows, start = [], 0
            for count, candidates in zip(counts, actions, strict=True):
                current = features[start:start + count]
                if count:
                    windows = current.unsqueeze(0)
                    attended, _ = self.context_attention(windows, windows, windows, need_weights=False)
                    contextual = self.context_norm(current + attended.squeeze(0))
                    pooled = torch.cat((current.mean(0), current.max(0).values))
                else:
                    contextual = current
                    pooled = features.new_zeros(2 * self.drop_head.in_features)
                drops = self.drop_head(contextual).squeeze(-1)
                stop = self.stop_head(torch.cat((pooled, pooled.new_tensor([math.log1p(count)])))).reshape(())
                pairs = [candidate for candidate in candidates if len(candidate) == 2]
                pair_scores = []
                if pairs:
                    indices = torch.tensor(pairs, device=contextual.device)
                    first, second = contextual[indices[:, 0]], contextual[indices[:, 1]]
                    pair_features = torch.cat((first + second, (first - second).abs(), first * second), dim=-1)
                    pair_scores = self.pair_head(pair_features).squeeze(-1).unbind()
                pair_iterator = iter(pair_scores)
                scores = []
                for candidate in candidates:
                    if not candidate:
                        score = stop
                    elif len(candidate) == 1:
                        score = drops[candidate[0]]
                    else:
                        score = next(pair_iterator)
                    scores.append(score)
                rows.append(torch.stack(scores))
                start += count
            return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-torch.inf)

    return JointDropStopStudent()


def _encode(model, tokenizer, states, device):
    queries, contexts, counts, actions = [], [], [], []
    for state in states:
        sentences = state["sentences"]
        original = state.get("original_indices", list(range(len(sentences))))
        candidates = enumerate_actions(original, model.max_pairs)
        if state.get("candidate_actions", candidates) != candidates:
            raise ValueError("Candidate actions differ from inference enumeration")
        positions = {index: position for position, index in enumerate(original)}
        actions.append([[positions[index] for index in action] for action in candidates])
        counts.append(len(sentences))
        for index, sentence in enumerate(sentences):
            queries.append(state["query"])
            contexts.append(format_sentence_input(
                sentence, sentences[index - 1] if index else "", index, len(sentences)))
    encoded = None
    if queries:
        tokens = tokenizer(queries, contexts, truncation="longest_first", max_length=MAX_LENGTH,
                           padding=True, return_tensors="pt")
        encoded = {name: value.to(device) for name, value in tokens.items()}
    return model(encoded, counts, actions)


def _validate_states(states, max_pairs):
    if not states:
        raise ValueError("Training and development state lists must be nonempty")
    for state in states:
        sentences, indices, candidates, target = (state["sentences"], state["original_indices"],
                                                 state["candidate_actions"], state["target_action"])
        if (state.get("budget_exhausted") or not state.get("question_id") or not state.get("query_id")
                or not isinstance(state["query"], str) or not isinstance(sentences, list)
                or not all(isinstance(sentence, str) for sentence in sentences)
                or len(indices) != len(sentences) or any(type(index) is not int or index < 0 for index in indices)
                or indices != sorted(set(indices)) or candidates != enumerate_actions(indices, max_pairs)
                or type(target) is not int or not 0 <= target < len(candidates)):
            raise ValueError("Each complete state needs matching sentence indices and joint-action targets")


def _choose_action(logits, candidates):
    import torch

    stop = len(candidates) - 1
    active = logits[0, :stop + 1]
    if candidates[-1] != [] or not torch.isfinite(active).all():
        raise RuntimeError("Non-finite joint-action scores or missing STOP")
    if not stop or active[stop] >= active[:stop].max():
        return stop
    return int(active[:stop].argmax().item())


def action_metrics(model, tokenizer, states, device):
    import torch
    from torch.nn import functional as F

    model.eval()
    losses = []
    correct = teacher_stops = predicted_stops = correct_stops = predicted_pairs = teacher_pairs = 0
    with torch.inference_mode():
        for state in states:
            logits = _encode(model, tokenizer, [state], device).float()
            target = state["target_action"]
            loss = F.cross_entropy(logits, torch.tensor([target], device=device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite joint-action evaluation loss")
            candidates = state["candidate_actions"]
            prediction = _choose_action(logits, candidates)
            stop = len(candidates) - 1
            losses.append(float(loss.item()))
            correct += prediction == target
            teacher_stops += target == stop
            predicted_stops += prediction == stop
            correct_stops += prediction == stop and target == stop
            predicted_pairs += len(candidates[prediction]) == 2
            teacher_pairs += len(candidates[target]) == 2
    count = len(states)
    return {"states": count, "loss": sum(losses) / count, "action_accuracy": correct / count,
            "teacher_stop_fraction": teacher_stops / count, "predicted_stop_fraction": predicted_stops / count,
            "always_stop_accuracy": teacher_stops / count, "teacher_pair_fraction": teacher_pairs / count,
            "predicted_pair_fraction": predicted_pairs / count,
            "stop_precision": correct_stops / predicted_stops if predicted_stops else None,
            "stop_recall": correct_stops / teacher_stops if teacher_stops else None}


def save_filter(model, tokenizer, output_dir, model_name, revision):
    from safetensors.torch import save_file

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(folder / "encoder", safe_serialization=True)
    tokenizer.save_pretrained(folder / "tokenizer")
    heads = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()
             if not name.startswith("encoder.")}
    save_file(heads, str(folder / "heads.safetensors"))
    (folder / "filter_config.json").write_text(json.dumps({
        "architecture": ARCHITECTURE, "model_name": str(model_name), "model_revision": revision,
        "max_length": MAX_LENGTH, "max_pairs": model.max_pairs, "candidate_order": CANDIDATE_ORDER,
        "context_attention_heads": CONTEXT_HEADS, "context_attention_dropout": CONTEXT_DROPOUT,
        "stop_pooling": STOP_POOLING, "pair_features": "sum_abs_difference_product",
        "stop_action_index": "last_candidate",
    }, indent=2) + "\n")


def load_filter(path, device="cuda"):
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    folder = Path(path)
    config = json.loads((folder / "filter_config.json").read_text())
    expected = {"architecture": ARCHITECTURE, "max_length": MAX_LENGTH,
                "candidate_order": CANDIDATE_ORDER, "context_attention_heads": CONTEXT_HEADS,
                "context_attention_dropout": CONTEXT_DROPOUT, "stop_pooling": STOP_POOLING,
                "pair_features": "sum_abs_difference_product", "stop_action_index": "last_candidate"}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint uses a different joint-deletion architecture")
    model = _wrap_encoder(AutoModel.from_pretrained(folder / "encoder", local_files_only=True), config["max_pairs"])
    heads = load_file(str(folder / "heads.safetensors"))
    if set(heads) != {key for key in model.state_dict() if not key.startswith("encoder.")}:
        raise ValueError("Joint checkpoint has missing or unexpected head parameters")
    for name in ("drop_head", "stop_head", "context_attention", "context_norm", "pair_head"):
        getattr(model, name).load_state_dict({key.removeprefix(name + "."): value for key, value in heads.items()
                                             if key.startswith(name + ".")}, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(folder / "tokenizer", local_files_only=True, use_fast=True)
    return model.to(device).eval(), tokenizer


def train_lookahead_student(train_states, dev_states, output_dir, model_name, revision,
                            max_epochs=20, patience=3, on_epoch=None, device="cuda", max_pairs=128,
                            max_seconds=3000):
    """Train direct joint actions; select the checkpoint by development action CE."""
    if str(device).startswith("mps"):
        raise ValueError("MPS is reserved for other work; use CUDA or CPU fixtures")
    if max_epochs < 1 or patience < 1 or (max_seconds is not None and
                                        (not math.isfinite(max_seconds) or max_seconds <= 0)):
        raise ValueError("max_epochs, patience, and max_seconds must be positive")
    _validate_states(train_states, max_pairs)
    _validate_states(dev_states, max_pairs)
    if {s["question_id"] for s in train_states} & {s["question_id"] for s in dev_states}:
        raise ValueError("Training and development original questions must be disjoint")

    import torch
    from torch.nn import functional as F
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    started = time.monotonic()
    seed, learning_rate, accumulation = 42, 2e-5, 4
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)
    model = _wrap_encoder(AutoModel.from_pretrained(model_name, revision=revision), max_pairs).to(device)
    initial_train = action_metrics(model, tokenizer, train_states, device)
    initial_dev = action_metrics(model, tokenizer, dev_states, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    updates = math.ceil(len(train_states) / accumulation) * max_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * updates), updates)
    cuda = str(device).startswith("cuda")
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16)
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    # The evaluated initialization is a safe fallback if the deadline cuts the first epoch short.
    best_loss, best_epoch, bad_epochs = (initial_dev["loss"], 0, 0) if max_seconds is not None else (math.inf, 0, 0)
    if max_seconds is not None:
        save_filter(model, tokenizer, folder / "best_model", model_name, revision)
    valid_updates = skipped_updates = 0
    first_gradient_norm, history = None, []
    partial_epoch, time_limited = None, False
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = list(range(len(train_states)))
        random.Random(seed + epoch).shuffle(order)
        total_loss = 0.0
        epoch_updates = 0
        for start in range(0, len(order), accumulation):
            if max_seconds is not None and time.monotonic() - started >= max_seconds:
                time_limited = True
                partial_epoch = {"epoch": epoch, "completed_states": start,
                                 "completed_optimizer_updates": epoch_updates,
                                 "evaluated": False, "selected": False}
                break
            ids = order[start:start + accumulation]
            optimizer.zero_grad(set_to_none=True)
            for index in ids:
                state = train_states[index]
                with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=dtype, enabled=cuda):
                    logits = _encode(model, tokenizer, [state], device)
                loss = F.cross_entropy(logits.float(), torch.tensor([state["target_action"]], device=device))
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite joint-action training loss")
                total_loss += float(loss.item())
                scaler.scale(loss / len(ids)).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if first_gradient_norm is None and torch.isfinite(norm):
                first_gradient_norm = float(norm.item())
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                valid_updates += 1
                epoch_updates += 1
            else:
                skipped_updates += 1
        if time_limited:
            break
        train, dev = (action_metrics(model, tokenizer, states, device) for states in (train_states, dev_states))
        if dev["loss"] < best_loss:
            best_loss, best_epoch, bad_epochs = dev["loss"], epoch, 0
            save_filter(model, tokenizer, folder / "best_model", model_name, revision)
        else:
            bad_epochs += 1
        record = {"epoch": epoch, "training_pass_loss": total_loss / len(train_states), "train": train, "dev": dev,
                  "optimizer_updates": valid_updates, "skipped_updates": skipped_updates,
                  "best_epoch": best_epoch, "bad_epochs": bad_epochs}
        history.append(record)
        (folder / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
        if on_epoch:
            on_epoch(record)
        if bad_epochs >= patience:
            break
    if not valid_updates:
        raise RuntimeError("No valid optimizer updates; refusing to mark the joint student trained")
    model, tokenizer = load_filter(folder / "best_model", device)
    digest = lambda states: hashlib.sha256(json.dumps(
        states, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    final_train = action_metrics(model, tokenizer, train_states, device)
    final_dev = action_metrics(model, tokenizer, dev_states, device)
    elapsed = time.monotonic() - started
    report = {"status": "complete", "architecture": ARCHITECTURE, "max_pairs": max_pairs,
              "objective": "Cross-entropy over single deletion, joint deletion, and STOP",
              "best_model": str(folder / "best_model"), "selection_metric": "dev_action_cross_entropy",
              "best_epoch": best_epoch, "best_dev_action_loss": best_loss,
              "actual_epochs": len(history), "max_epochs": max_epochs, "patience": patience,
              "stopped_early": bad_epochs >= patience, "initial_train": initial_train, "initial_dev": initial_dev,
              "time_limit_seconds": max_seconds, "training_elapsed_seconds": elapsed,
              "time_limit_reached": time_limited, "partial_epoch": partial_epoch,
              "stop_reason": "time_limit" if time_limited else "early_stopping" if bad_epochs >= patience else "max_epochs",
              "selected_checkpoint_trained": best_epoch > 0,
              "checkpoint_candidates": "Fully completed training epochs" if max_seconds is None else
                                       "Evaluated initialization and fully completed epochs only",
              "final_train": final_train, "final_dev": final_dev,
              "train_states": len(train_states), "dev_states": len(dev_states),
              "train_groups": len({s["query_id"] for s in train_states}),
              "dev_groups": len({s["query_id"] for s in dev_states}),
              "train_questions": len({s["question_id"] for s in train_states}),
              "dev_questions": len({s["question_id"] for s in dev_states}),
              "train_states_sha256": digest(train_states), "dev_states_sha256": digest(dev_states),
              "model_name": str(model_name), "model_revision": revision, "learning_rate": learning_rate,
              "gradient_accumulation": accumulation, "weight_decay": 0.01, "warmup_ratio": 0.1,
              "scheduler": "linear", "seed": seed, "device": str(device),
              "training_precision": str(dtype) if cuda else "torch.float32",
              "optimizer_updates": valid_updates, "skipped_updates": skipped_updates,
              "first_gradient_norm": first_gradient_norm,
              "note": "Joint actions remove both sentences directly; actual retrieval is evaluated separately."}
    (folder / "training_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def select_sentences(model, tokenizer, query, sentences, device="cuda"):
    import torch

    remaining, actions = list(range(len(sentences))), []
    model.eval()
    with torch.inference_mode():
        while remaining:
            state = {"query": query, "sentences": [sentences[index] for index in remaining],
                     "original_indices": remaining}
            candidates = enumerate_actions(remaining, model.max_pairs)
            action = _choose_action(_encode(model, tokenizer, [state], device), candidates)
            dropped = candidates[action]
            if not dropped:
                break
            actions.append({"action": "DROP_PAIR" if len(dropped) == 2 else "DROP",
                            "original_indices": dropped})
            remaining = [index for index in remaining if index not in dropped]
    actions.append({"action": "STOP"})
    return {"retained_indices": remaining, "sentences": [sentences[index] for index in remaining], "actions": actions}
