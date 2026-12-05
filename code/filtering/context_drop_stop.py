"""DROP-only sentence attention ablation; the STOP head keeps its original inputs."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

from filtering.drop_stop_student import _encode, _validate_states, select_sentences
from filtering.drop_stop_training import action_metrics

ARCHITECTURE = "minilm_drop_context_attention_v1"
MAX_LENGTH = 384
CONTEXT_HEADS = 6
CONTEXT_DROPOUT = 0.1
STOP_POOLING = "raw_mean_max_cls_and_log1p_sentence_count"


def _wrap_encoder(encoder):
    import torch
    from torch import nn

    class ContextDropStopStudent(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            hidden = encoder.config.hidden_size
            # Preserve the original heads' initialization order before adding context.
            self.drop_head = nn.Linear(hidden, 1)
            self.stop_head = nn.Linear(2 * hidden + 1, 1)
            self.context_attention = nn.MultiheadAttention(
                hidden, CONTEXT_HEADS, dropout=CONTEXT_DROPOUT, batch_first=True)
            self.context_norm = nn.LayerNorm(hidden)

        def forward(self, encoded, counts):
            if sum(counts):
                features = self.encoder(**encoded).last_hidden_state[:, 0]
            else:
                features = self.drop_head.weight.new_empty((0, self.drop_head.in_features))
            rows, start = [], 0
            for count in counts:
                current = features[start:start + count]
                if count:
                    windows = current.unsqueeze(0)
                    attended, _ = self.context_attention(windows, windows, windows, need_weights=False)
                    context = self.context_norm(current + attended.squeeze(0))
                    pooled = torch.cat((current.mean(0), current.max(0).values))
                else:
                    context = current
                    pooled = features.new_zeros(2 * self.drop_head.in_features)
                drops = self.drop_head(context).squeeze(-1)
                # STOP deliberately uses raw CLS features, as in the original model.
                stop = self.stop_head(torch.cat((pooled, pooled.new_tensor([math.log1p(count)]))))
                rows.append(torch.cat((drops, stop.reshape(1))))
                start += count
            return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-torch.inf)

    return ContextDropStopStudent()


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
        "max_length": MAX_LENGTH, "context_mode": "current_remaining_prev_pos",
        "context_attention_heads": CONTEXT_HEADS, "context_attention_dropout": CONTEXT_DROPOUT,
        "context_layers": 1, "context_feed_forward": False, "stop_pooling": STOP_POOLING,
        "hidden_size": model.drop_head.in_features, "stop_action_index": "number_of_remaining_sentences",
    }, indent=2) + "\n")


def load_filter(path, device="cuda"):
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    folder = Path(path)
    config = json.loads((folder / "filter_config.json").read_text())
    expected = {"architecture": ARCHITECTURE, "max_length": MAX_LENGTH,
                "context_attention_heads": CONTEXT_HEADS, "context_attention_dropout": CONTEXT_DROPOUT,
                "context_layers": 1, "context_feed_forward": False, "stop_pooling": STOP_POOLING}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint uses a different context DROP/STOP architecture")
    model = _wrap_encoder(AutoModel.from_pretrained(folder / "encoder", local_files_only=True))
    heads = load_file(str(folder / "heads.safetensors"))
    expected_heads = {key for key in model.state_dict() if not key.startswith("encoder.")}
    if set(heads) != expected_heads:
        raise ValueError("Context checkpoint has missing or unexpected head parameters")
    for name in ("drop_head", "stop_head", "context_attention", "context_norm"):
        getattr(model, name).load_state_dict({
            key.removeprefix(name + "."): value for key, value in heads.items() if key.startswith(name + ".")
        }, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(folder / "tokenizer", local_files_only=True, use_fast=True)
    return model.to(device).eval(), tokenizer


def train_context_student(train_states, dev_states, output_dir, model_name, revision,
                          max_epochs=20, patience=3, on_epoch=None, device="cuda"):
    """Use the larger experiment's optimizer/early stopping with only DROP context changed."""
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
                    raise RuntimeError("Non-finite context-student action loss")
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
        raise RuntimeError("No valid optimizer updates; refusing to mark the context student trained")
    model, tokenizer = load_filter(folder / "best_model", device)
    final_train = action_metrics(model, tokenizer, train_states, device)
    final_dev = action_metrics(model, tokenizer, dev_states, device)
    digest = lambda states: hashlib.sha256(json.dumps(
        states, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    report = {"status": "complete", "architecture": ARCHITECTURE,
              "context_attention_heads": CONTEXT_HEADS, "context_attention_dropout": CONTEXT_DROPOUT,
              "stop_pooling": STOP_POOLING, "best_model": str(folder / "best_model"),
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
              "rng_reset_after_initialization": False,
              "device": str(device), "training_precision": str(dtype) if cuda else "torch.float32",
              "optimizer_updates": valid_updates, "skipped_updates": skipped_updates,
              "first_gradient_norm": first_gradient_norm,
              "note": "Only DROP scoring adds context; raw CLS STOP pooling is unchanged."
                      " Context parameter initialization naturally consumes extra RNG draws; no additional reseeding is applied."}
    (folder / "training_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
