"""MiniLM sentence-deletion student. The teacher and document scoring live elsewhere."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MAX_LENGTH = 384
ARCHITECTURE = "minilm_drop_stop_v1"


def format_sentence_input(sentence, previous, index, count):
    previous = previous.strip() if previous and previous.strip() else "(start)"
    return f"[Step {index + 1}/{count}] Previous: {previous} [TARGET] Current: {sentence}"


def _wrap_encoder(encoder):
    import torch
    from torch import nn

    class DropStopStudent(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            hidden = encoder.config.hidden_size
            self.drop_head = nn.Linear(hidden, 1)
            self.stop_head = nn.Linear(2 * hidden + 1, 1)

        def forward(self, encoded, counts):
            # Candidate windows stay separate; STOP pools their CLS features.
            if sum(counts):
                features = self.encoder(**encoded).last_hidden_state[:, 0]
            else:
                features = self.drop_head.weight.new_empty((0, self.drop_head.in_features))
            drops = self.drop_head(features).squeeze(-1)
            rows, start = [], 0
            for count in counts:
                current = features[start:start + count]
                pooled = (torch.cat((current.mean(0), current.max(0).values)) if count
                          else features.new_zeros(2 * self.drop_head.in_features))
                stop = self.stop_head(torch.cat((pooled, pooled.new_tensor([math.log1p(count)]))))
                rows.append(torch.cat((drops[start:start + count], stop.reshape(1))))
                start += count
            return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-torch.inf)

    return DropStopStudent()


def _encode(model, tokenizer, states, device):
    queries, contexts, counts = [], [], []
    for state in states:
        sentences = state["sentences"]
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
    return model(encoded, counts)


def _validate_states(states):
    if not states:
        raise ValueError("Training and development state lists must be nonempty")
    for state in states:
        sentences, target = state["sentences"], state["target_action"]
        if (not isinstance(state["query"], str) or not isinstance(sentences, list)
                or not all(isinstance(sentence, str) for sentence in sentences)
                or type(target) is not int or not 0 <= target <= len(sentences)):
            raise ValueError("Each state needs query, sentences, and an action index; N means STOP")
        if not state.get("question_id"):
            raise ValueError("Each state must identify its original question")


def _choose_action(logits, count):
    import torch

    active = logits[0, :count + 1]
    if not torch.isfinite(active).all():
        raise RuntimeError("Non-finite student action scores")
    if not count or active[count] >= active[:count].max():
        return count  # Prefer STOP when action scores tie.
    return int(active[:count].argmax().item())


def _evaluate(model, tokenizer, states, device):
    import torch
    from torch.nn import functional as F

    model.eval()
    losses, correct, true_stop, predicted_stop, correct_stop = [], 0, 0, 0, 0
    with torch.inference_mode():
        for state in states:
            logits = _encode(model, tokenizer, [state], device)
            target = torch.tensor([state["target_action"]], device=device)
            loss = F.cross_entropy(logits.float(), target)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite development action loss")
            stop = len(state["sentences"])
            prediction = _choose_action(logits, stop)
            losses.append(float(loss.item()))
            correct += prediction == state["target_action"]
            true_stop += state["target_action"] == stop
            predicted_stop += prediction == stop
            correct_stop += prediction == stop and state["target_action"] == stop
    return {"states": len(states), "loss": sum(losses) / len(losses),
            "action_accuracy": correct / len(states), "teacher_stop_fraction": true_stop / len(states),
            "predicted_stop_fraction": predicted_stop / len(states),
            "stop_precision": correct_stop / predicted_stop if predicted_stop else None,
            "stop_recall": correct_stop / true_stop if true_stop else None}


def save_filter(model, tokenizer, output_dir, model_name=MODEL_NAME, revision=MODEL_REVISION):
    from safetensors.torch import save_file

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(folder / "encoder", safe_serialization=True)
    tokenizer.save_pretrained(folder / "tokenizer")
    heads = {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()
             if name.startswith(("drop_head.", "stop_head."))}
    save_file(heads, str(folder / "heads.safetensors"))
    (folder / "filter_config.json").write_text(json.dumps({
        "architecture": ARCHITECTURE, "model_name": str(model_name), "model_revision": revision,
        "max_length": MAX_LENGTH, "context_mode": "current_remaining_prev_pos",
        "stop_pooling": "mean_max_cls_and_log1p_sentence_count",
        "hidden_size": model.drop_head.in_features, "stop_action_index": "number_of_remaining_sentences",
    }, indent=2) + "\n")


def load_filter(path, device="cuda"):
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    folder = Path(path)
    config = json.loads((folder / "filter_config.json").read_text())
    if config["architecture"] != ARCHITECTURE or config["max_length"] != MAX_LENGTH:
        raise ValueError("Checkpoint uses a different student architecture or token limit")
    model = _wrap_encoder(AutoModel.from_pretrained(folder / "encoder", local_files_only=True))
    heads = load_file(str(folder / "heads.safetensors"))
    for name in ("drop_head", "stop_head"):
        getattr(model, name).load_state_dict({
            key.removeprefix(name + "."): value for key, value in heads.items() if key.startswith(name + ".")
        }, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(folder / "tokenizer", local_files_only=True, use_fast=True)
    return model.to(device).eval(), tokenizer


def train_filter(train_states, dev_states, output_dir, model_name=MODEL_NAME,
                 revision=MODEL_REVISION, epochs=3, learning_rate=2e-5,
                 gradient_accumulation=4, seed=42, device="cuda"):
    import torch
    from torch.nn import functional as F
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    if str(device).startswith("mps"):
        raise ValueError("Use CUDA for this pilot; local MPS is reserved for other work")
    if epochs < 1 or gradient_accumulation < 1:
        raise ValueError("epochs and gradient_accumulation must be positive")
    _validate_states(train_states)
    _validate_states(dev_states)
    if {s["question_id"] for s in train_states} & {s["question_id"] for s in dev_states}:
        raise ValueError("Filter training and development must use different original questions")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)
    model = _wrap_encoder(AutoModel.from_pretrained(model_name, revision=revision)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    updates = math.ceil(len(train_states) / gradient_accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * updates), updates)
    cuda = str(device).startswith("cuda")
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16)
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    best_loss, best_epoch, valid_updates, skipped_updates, history = math.inf, None, 0, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_states)))
        random.Random(seed + epoch).shuffle(order)
        total_loss = 0.0
        for start in range(0, len(order), gradient_accumulation):
            ids = order[start:start + gradient_accumulation]
            optimizer.zero_grad(set_to_none=True)
            for index in ids:
                state = train_states[index]
                target = torch.tensor([state["target_action"]], device=device)
                with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=dtype, enabled=cuda):
                    logits = _encode(model, tokenizer, [state], device)
                loss = F.cross_entropy(logits.float(), target)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite student action loss")
                total_loss += float(loss.item())
                scaler.scale(loss / len(ids)).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                valid_updates += 1
            else:
                skipped_updates += 1
        dev = _evaluate(model, tokenizer, dev_states, device)
        record = {"epoch": epoch, "train_action_loss": total_loss / len(train_states), "dev": dev,
                  "optimizer_updates": valid_updates, "skipped_updates": skipped_updates}
        history.append(record)
        if dev["loss"] < best_loss:
            best_loss, best_epoch = dev["loss"], epoch
            save_filter(model, tokenizer, folder / "best_model", model_name, revision)
        (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    if not valid_updates:
        raise RuntimeError("No valid optimizer updates; refusing to mark the student trained")
    digest = lambda states: hashlib.sha256(json.dumps(
        states, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    result = {"best_model": str(folder / "best_model"), "best_epoch": best_epoch,
              "best_dev_action_loss": best_loss, "train_states": len(train_states), "dev_states": len(dev_states),
              "train_questions": len({s["question_id"] for s in train_states}),
              "dev_questions": len({s["question_id"] for s in dev_states}),
              "train_states_sha256": digest(train_states), "dev_states_sha256": digest(dev_states),
              "model_name": str(model_name), "model_revision": revision, "epochs": epochs,
              "learning_rate": learning_rate, "gradient_accumulation": gradient_accumulation,
              "seed": seed, "device": str(device), "optimizer_updates": valid_updates,
              "skipped_updates": skipped_updates, "selection_metric": "dev_action_cross_entropy",
              "note": "Teacher-action agreement is diagnostic; evaluate actual retrieval separately."}
    (folder / "training_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def select_sentences(model, tokenizer, query, sentences, device="cuda"):
    import torch

    remaining, actions = list(range(len(sentences))), []
    model.eval()
    with torch.inference_mode():
        while remaining:
            current = [sentences[index] for index in remaining]
            logits = _encode(model, tokenizer, [{"query": query, "sentences": current}], device)
            action = _choose_action(logits, len(remaining))
            if action == len(remaining):
                break
            actions.append({"action": "DROP", "original_index": remaining.pop(action), "current_index": action})
    actions.append({"action": "STOP"})
    return {"retained_indices": remaining, "sentences": [sentences[index] for index in remaining],
            "actions": actions}
