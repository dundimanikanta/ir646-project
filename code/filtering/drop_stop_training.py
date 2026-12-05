"""Larger DROP/STOP student training with development-based early stopping."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

from filtering.drop_stop_student import (
    _encode, _evaluate, _validate_states, _wrap_encoder, load_filter, save_filter,
)


def action_metrics(model, tokenizer, states, device):
    """Extend the existing evaluator with exact DROP accuracy and a STOP baseline."""
    result = _evaluate(model, tokenizer, states, device)
    stops = sum(state["target_action"] == len(state["sentences"]) for state in states)
    drops = len(states) - stops
    correct = round(result["action_accuracy"] * len(states))
    correct_stops = round((result["stop_recall"] or 0) * stops)
    predicted_stops = round(result["predicted_stop_fraction"] * len(states))
    result.update(always_stop_accuracy=stops / len(states), drop_states=drops,
                  drop_action_accuracy=(correct - correct_stops) / drops if drops else None,
                  drop_decision_recall=(drops - predicted_stops + correct_stops) / drops if drops else None)
    return result


def train_student(train_states, dev_states, output_dir, model_name, revision,
                  max_epochs=20, patience=3, on_epoch=None, device="cuda"):
    """Keep the pilot recipe; select the checkpoint only by development action CE."""
    if str(device).startswith("mps"):
        raise ValueError("MPS is reserved for other work; use CUDA or CPU fixtures")
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must be positive")
    _validate_states(train_states)
    _validate_states(dev_states)
    if {s["question_id"] for s in train_states} & {s["question_id"] for s in dev_states}:
        raise ValueError("Training and development original questions must be disjoint")

    import torch
    from torch.nn import functional as F
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    seed, learning_rate, accumulation = 42, 2e-5, 4
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=True)
    model = _wrap_encoder(AutoModel.from_pretrained(model_name, revision=revision)).to(device)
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
    best_loss, best_epoch, bad_epochs = math.inf, None, 0
    valid_updates, skipped_updates, first_gradient_norm, history = 0, 0, None, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = list(range(len(train_states)))
        random.Random(seed + epoch).shuffle(order)
        total_loss = 0.0
        for start in range(0, len(order), accumulation):
            ids = order[start:start + accumulation]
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
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if first_gradient_norm is None and torch.isfinite(norm):
                first_gradient_norm = float(norm.item())
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                valid_updates += 1
            else:
                skipped_updates += 1
        train = action_metrics(model, tokenizer, train_states, device)
        dev = action_metrics(model, tokenizer, dev_states, device)
        if dev["loss"] < best_loss:
            best_loss, best_epoch, bad_epochs = dev["loss"], epoch, 0
            save_filter(model, tokenizer, folder / "best_model", model_name, revision)
        else:
            bad_epochs += 1
        record = {"epoch": epoch, "training_pass_loss": total_loss / len(train_states),
                  "train": train, "dev": dev, "optimizer_updates": valid_updates,
                  "skipped_updates": skipped_updates, "best_epoch": best_epoch, "bad_epochs": bad_epochs}
        history.append(record)
        (folder / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
        if on_epoch:
            on_epoch(record)
        if bad_epochs >= patience:
            break
    if not valid_updates:
        raise RuntimeError("No valid optimizer updates; refusing to mark the student trained")
    model, tokenizer = load_filter(folder / "best_model", device)
    final_train = action_metrics(model, tokenizer, train_states, device)
    final_dev = action_metrics(model, tokenizer, dev_states, device)
    digest = lambda states: hashlib.sha256(json.dumps(
        states, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    report = {"status": "complete", "best_model": str(folder / "best_model"),
              "selection_metric": "dev_action_cross_entropy", "best_epoch": best_epoch,
              "best_dev_action_loss": best_loss, "actual_epochs": len(history), "max_epochs": max_epochs,
              "patience": patience, "stopped_early": bad_epochs >= patience,
              "initial_train": initial_train, "initial_dev": initial_dev,
              "final_train": final_train, "final_dev": final_dev,
              "train_states": len(train_states), "dev_states": len(dev_states),
              "train_groups": len({s["query_id"] for s in train_states}),
              "dev_groups": len({s["query_id"] for s in dev_states}),
              "train_questions": len({s["question_id"] for s in train_states}),
              "dev_questions": len({s["question_id"] for s in dev_states}),
              "train_states_sha256": digest(train_states), "dev_states_sha256": digest(dev_states),
              "model_name": str(model_name), "model_revision": revision,
              "learning_rate": learning_rate, "gradient_accumulation": accumulation,
              "weight_decay": 0.01, "warmup_ratio": 0.1, "scheduler": "linear", "seed": seed,
              "device": str(device), "training_precision": str(dtype) if cuda else "torch.float32",
              "optimizer_updates": valid_updates, "skipped_updates": skipped_updates,
              "first_gradient_norm": first_gradient_norm,
              "note": "Teacher-action agreement is diagnostic; evaluate actual retrieval separately."}
    (folder / "training_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
