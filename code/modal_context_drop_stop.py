"""Portable context-aware DROP ablation; launch through start_context_drop_stop.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

import modal_agentir as baseline
from agentir_config import MODEL_ID, QUERY_PREFIX, REVISIONS, TrainingConfig, atomic_json, fingerprint
from agentir_workload import encode, query_text
from prepare_context_transfer import ADAPTER_SHA256, verify_bundle

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/context_drop_stop")
VOLUME_NAME = "ir646-context-drop-stop"
MOUNT_FILES = ("modal_context_drop_stop.py", "prepare_context_transfer.py",
               "filtering/context_drop_stop.py", "filtering/drop_stop_student.py",
               "filtering/drop_stop_training.py", "filtering/drop_stop_pool_eval.py",
               "filtering/drop_stop_teacher.py", "filtering/teacher_usefulness.py")
SOURCE_FILES = MOUNT_FILES + ("agentir_config.py", "agentir_data.py", "agentir_workload.py", "modal_agentir.py")
app = modal.App("ir646-context-drop-stop")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = baseline.image.add_local_python_source("pysbd")
for name in MOUNT_FILES:
    image = image.add_local_file(str(HERE / name), "/root/" + name)
resources = dict(image=image, volumes={"/data": volume}, cpu=(4, 4), memory=(32768, 32768),
                 retries=0, max_containers=1, scaledown_window=2)


def _read(path):
    return json.loads(Path(path).read_text())


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sources():
    return {name: _sha(HERE / name) for name in SOURCE_FILES}


def _workspace(expected):
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != expected:
        raise ValueError("Authenticated workspace differs from the explicitly selected destination")


def _folder(run_id):
    folder = ROOT / "runs" / run_id
    manifest = _read(folder / "manifest.json")
    if fingerprint(manifest) != run_id or manifest["source_sha256"] != _sources():
        raise ValueError("Context experiment sources changed; prepare a new run")
    return folder, manifest


@app.function(**resources, timeout=1800)
def prepare(bundle_id: str, expected_workspace: str):
    from huggingface_hub import snapshot_download

    volume.reload()
    inputs = ROOT / "inputs" / bundle_id
    bundle = verify_bundle(inputs)
    if fingerprint(bundle) != bundle_id:
        raise ValueError("Uploaded bundle identity differs")
    _workspace(expected_workspace)
    metadata = _read(inputs / "retriever" / "metadata.json")
    if (metadata["model_id"] != MODEL_ID or metadata["model_revision"] != REVISIONS[MODEL_ID]
            or metadata["query_prefix"] != QUERY_PREFIX or metadata["adapter_sha256"] != ADAPTER_SHA256):
        raise ValueError("Portable retriever does not match the fixed-pool baseline")
    for name in ("agentir_config.py", "agentir_data.py", "agentir_workload.py", "modal_agentir.py"):
        if _sha(HERE / name) != metadata["source_sha256"][name]:
            raise ValueError(f"Historical inference helper changed: {name}")
    train = _rows(inputs / "data" / "train_states.jsonl")
    dev = _rows(inputs / "data" / "dev_states.jsonl")
    if (len(train), len(dev), len({row["query_id"] for row in train}),
            len({row["query_id"] for row in dev})) != (3588, 1619, 1000, 485):
        raise ValueError("Expected the cached 1000/485-group training dataset")
    if {row["question_id"] for row in train} & {row["question_id"] for row in dev}:
        raise ValueError("Training and development original questions overlap")
    final_dev = {row["query_id"]: row for row in dev}
    pool_rows = _rows(inputs / "pool" / "dev_rows.jsonl")
    if len(pool_rows) != 64:
        raise ValueError("Expected the unchanged 64-query development comparison")
    for row in pool_rows:
        if final_dev[row["query_id"]]["reasoning"] != row["teacher_reasoning"]:
            raise ValueError("Cached teacher states and fixed-pool reasoning disagree")
    cache = str(ROOT / "cache" / "huggingface")
    student_path = snapshot_download(metadata["student_model"], revision=metadata["student_revision"],
                                     cache_dir=cache, allow_patterns=["*.json", "*.safetensors", "vocab.txt"])
    model_path = snapshot_download(MODEL_ID, revision=metadata["model_revision"], cache_dir=cache,
                                   allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    manifest = {"implementation": "context_drop_only_ablation_v1", "bundle_id": bundle_id,
                "source_sha256": _sources(), "workspace": expected_workspace,
                "source_workspace": bundle["source_workspace"],
                "parent_larger_run_id": metadata["larger_run_id"], "pool_check_id": metadata["pool_check_id"],
                "teacher_adapter_sha256": ADAPTER_SHA256, "student_revision": metadata["student_revision"],
                "max_epochs": 20, "patience": 3, "seed": 42,
                "architecture_change": "One six-head attention layer before DROP; raw-CLS STOP inputs unchanged",
                "selection_metric": "Development action cross-entropy",
                "validation_scope": "Same development data as previous experiments; frozen Qwen saw DR-Synth",
                "browsecomp_used": False}
    run_id = fingerprint(manifest)
    folder = ROOT / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "manifest.json", manifest)
    atomic_json(folder / "prepared.json", {"inputs": str(inputs), "student_model_path": student_path,
                                           "retriever_model_path": model_path})
    volume.commit()
    return {"status": "prepared", "run_id": run_id, "bundle_id": bundle_id,
            "volume_root": str(folder).removeprefix("/data")}


@app.function(**resources, gpu=baseline.GPU, timeout=3900)
def train(run_id: str):
    from filtering.context_drop_stop import train_context_student

    volume.reload()
    folder, manifest = _folder(run_id)
    _workspace(manifest["workspace"])
    if (folder / "student_complete.json").exists():
        return _read(folder / "student_complete.json")
    prepared = _read(folder / "prepared.json")
    inputs = Path(prepared["inputs"])

    def progress(record):
        atomic_json(folder / "training_progress.json", record)
        volume.commit()

    result = train_context_student(_rows(inputs / "data" / "train_states.jsonl"),
                                   _rows(inputs / "data" / "dev_states.jsonl"), folder / "student",
                                   model_name=prepared["student_model_path"], revision=manifest["student_revision"],
                                   max_epochs=manifest["max_epochs"], patience=manifest["patience"], on_epoch=progress)
    result.update(run_id=run_id, status="complete")
    atomic_json(folder / "student_complete.json", result)
    volume.commit()
    return result


@app.function(**resources, gpu=baseline.GPU, timeout=3900)
def evaluate(run_id: str):
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer
    from filtering.context_drop_stop import load_filter, select_sentences
    from filtering.drop_stop_pool_eval import evaluate_student

    volume.reload()
    folder, manifest = _folder(run_id)
    _workspace(manifest["workspace"])
    if (folder / "evaluation_complete.json").exists():
        return _read(folder / "evaluation_complete.json")
    prepared = _read(folder / "prepared.json")
    inputs = Path(prepared["inputs"])
    metadata = _read(inputs / "retriever" / "metadata.json")
    config = TrainingConfig(**metadata["config"])
    vectors = np.concatenate([np.load(inputs / "pool" / "vectors" / f"{start:06d}.npy")
                              for start in range(0, 4096, 128)])
    if len(vectors) != 4096:
        raise ValueError("Fixed-pool embeddings are incomplete")
    student, student_tokenizer = load_filter(_read(folder / "student_complete.json")["best_model"])
    tokenizer = AutoTokenizer.from_pretrained(prepared["retriever_model_path"], padding_side="left")
    tokenizer.truncation_side = "right"
    model = AutoModel.from_pretrained(prepared["retriever_model_path"], torch_dtype=torch.float16,
                                      attn_implementation=config.attention)
    model = PeftModel.from_pretrained(model, inputs / "retriever" / "adapter").merge_and_unload().cuda().eval()
    model.config.use_cache = False
    model.requires_grad_(False)

    def score(row, reasonings):
        texts = [query_text({"query": row["query"], "reasoning": text}, tokenizer,
                            config.eval_query_tokens)[0] for text in reasonings]
        unique = list(dict.fromkeys(texts))
        embeddings = encode(model, tokenizer, unique, config.eval_query_tokens, config.query_batch_size, is_query=True)
        cached = dict(zip(unique, embeddings @ vectors.T, strict=True))
        return [cached[text].tolist() for text in texts]

    records, result = evaluate_student(
        _rows(inputs / "pool" / "dev_rows.jsonl"),
        lambda query, sentences: select_sentences(student, student_tokenizer, query, sentences), score,
        lambda text: tokenizer(text, add_special_tokens=False)["input_ids"],
        _read(inputs / "pool" / "key_to_index.json"), _rows(inputs / "pool" / "reference_predictions.jsonl"))
    with (folder / "pool_predictions.jsonl").open("w") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    result.update(run_id=run_id, status="complete", browsecomp_used=False,
                  validation_scope=manifest["validation_scope"])
    atomic_json(folder / "evaluation_complete.json", result)
    volume.commit()
    return result


@app.function(image=image, volumes={"/data": volume}, cpu=(0.125, 0.125), memory=(512, 1024),
              timeout=3 * 3600, retries=0, max_containers=1, scaledown_window=2)
def pipeline(bundle_id: str, expected_workspace: str):
    prepared = prepare.remote(bundle_id, expected_workspace)
    volume.reload()
    folder, _ = _folder(prepared["run_id"])
    state = {**prepared, "status": "running"}

    def persist(stage):
        volume.reload()
        state["stage"] = stage
        atomic_json(folder / "pipeline_report.json", state)
        volume.commit()
        print(json.dumps(state), flush=True)

    try:
        persist("student_training")
        state["student"] = train.remote(prepared["run_id"])
        persist("fixed_pool_evaluation")
        state["evaluation"] = evaluate.remote(prepared["run_id"])
        state["status"] = "complete"
        persist("complete")
        return state
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error))
        persist("failed")
        raise
