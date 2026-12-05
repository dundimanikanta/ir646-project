"""Full DR-Synth joint-deletion filter training followed by full BrowseComp replay."""
from __future__ import annotations

import hashlib
import json
import time
import zipfile
from pathlib import Path

import modal
import modal_context_drop_stop as context
from agentir_config import AGENTS, MODEL_ID, REVISIONS, TrainingConfig, atomic_json, fingerprint
from agentir_workload import encode, evaluate as evaluate_replay, query_text
from filtering.drop_stop_teacher import prepare_pilot, rebuild, split_reasoning
from filtering.lookahead_teacher import generate_trajectory
from filtering.teacher_usefulness import identity
from prepare_context_transfer import ADAPTER_SHA256, _digest, _safe_path

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/context_drop_stop")
VOLUME_NAME = "ir646-context-drop-stop"
WORKSPACE = "manikantaganeni"
MAX_PAIRS = 128
app = modal.App("ir646-full-lookahead-filter")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
NEW_FILES = ("modal_full_lookahead_filter.py", "filtering/lookahead_teacher.py",
             "filtering/lookahead_student.py")
image = context.image
for name in NEW_FILES:
    image = image.add_local_file(str(HERE / name), "/root/" + name)
resources = dict(image=image, volumes={"/data": volume}, cpu=(4, 4), memory=(32768, 32768),
                 retries=0, max_containers=1, scaledown_window=2)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    with temporary.open("w") as handle:
        for row in data:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sources():
    return {name: context._sha(HERE / name) for name in tuple(dict.fromkeys(NEW_FILES + context.SOURCE_FILES))}


def folder_for(run_id):
    folder = ROOT / "full_runs" / run_id
    manifest = read(folder / "manifest.json")
    if fingerprint(manifest) != run_id or manifest["source_sha256"] != sources():
        raise ValueError("Full experiment source identity changed")
    return folder, manifest


def token_key(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


@app.function(**resources, timeout=7200)
def prepare(bundle_id: str, expected_workspace: str):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    volume.reload()
    context._workspace(expected_workspace)
    if expected_workspace != WORKSPACE:
        raise ValueError("The full run is authorized in the new workspace")
    archive = ROOT / "full_imports" / (bundle_id + ".zip")
    inputs = ROOT / "full_inputs" / bundle_id
    inputs.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        bundle = json.loads(zipped.read("full_manifest.json"))
        if fingerprint(bundle) != bundle_id or bundle["format"] != "ir646_full_filter_transfer_v1":
            raise ValueError("Full input bundle identity changed")
        for name, expected in bundle["files"].items():
            target = _safe_path(inputs, name)
            if not target.exists() or _digest(target) != expected:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(name) as incoming, target.open("wb") as outgoing:
                    import shutil
                    shutil.copyfileobj(incoming, outgoing)
            if _digest(target) != expected:
                raise ValueError(f"Input checksum differs: {name}")
    atomic_json(inputs / "full_manifest.json", bundle)
    metadata = read(inputs / "retriever/metadata.json")
    if (metadata["model_id"] != MODEL_ID or metadata["model_revision"] != REVISIONS[MODEL_ID]
            or context._sha(inputs / "retriever/adapter/adapter_model.safetensors") != ADAPTER_SHA256):
        raise ValueError("The full experiment requires the frozen Baseline 4 retriever")
    for name in ("agentir_config.py", "agentir_data.py", "agentir_workload.py", "modal_agentir.py"):
        if context._sha(HERE / name) != metadata["source_sha256"][name]:
            raise ValueError(f"Historical retrieval code changed: {name}")
    cache = str(ROOT / "cache/huggingface")
    retriever_path = snapshot_download(MODEL_ID, revision=REVISIONS[MODEL_ID], cache_dir=cache,
                                       allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    student_path = snapshot_download(metadata["student_model"], revision=metadata["student_revision"],
                                     cache_dir=cache, allow_patterns=["*.json", "*.safetensors", "vocab.txt"])
    train, dev, audit = prepare_pilot(inputs / "data/webshaper_train.jsonl", 4753, 485)
    if len(train) != 4753 or len(dev) != 485:
        raise ValueError("All DR-Synth groups must be retained")
    if {r["question_id"] for r in train} & {r["question_id"] for r in dev}:
        raise ValueError("Filter training/development questions overlap")
    replay = read(inputs / "bcp/replay_complete.json")
    if context._sha(inputs / "bcp/replay_steps.jsonl") != replay["coverage_sha256"]:
        raise ValueError("Full BrowseComp replay checksum differs")
    steps = rows(inputs / "bcp/replay_steps.jsonl")
    coverage = read(inputs / "bcp/coverage.json")
    if (len(steps) != 127600 or len({r["step_id"] for r in steps}) != 127600 or
            any(sum(r["agent"] == a for r in coverage) != 830 for a in AGENTS)):
        raise ValueError("Full six-agent, 830-question evaluation is required")
    corpus_ids = set(read(inputs / "bcp/index/docids.json"))
    for name in ("qrel_evidence.txt.json", "qrel_golds.txt.json"):
        if not set().union(*(set(ids) for ids in read(inputs / "bcp" / name).values())) <= corpus_ids:
            raise ValueError("BrowseComp relevance documents are missing from the corpus")
    manifest = {"implementation": "full_joint_deletion_filter_v1", "workspace": expected_workspace,
                "bundle_id": bundle_id, "source_sha256": sources(), "train_groups": 4753,
                "dev_groups": 485, "max_epochs": 20, "patience": 3, "max_pairs": MAX_PAIRS,
                "teacher_adapter_sha256": ADAPTER_SHA256, "student_revision": metadata["student_revision"],
                "objective": "Known-positive rank, then margin against strongest competitor; single/pair DROP or STOP",
                "teacher_pool": "4096 cached DR-Synth texts plus all eight supplied group documents, token-deduplicated",
                "inference": "MiniLM learned DROP/DROP_PAIR/STOP; no relevance labels, cutoff, or retention percentage",
                "bcp_agents": list(AGENTS), "bcp_questions_per_agent": 830, "bcp_searches": 127600,
                "validation_scope": "Filter-question-held-out DR-Synth development; frozen Qwen previously saw DR-Synth",
                "paper_scope": "Our bounded joint-deletion adaptation, not a reproduction of RAR answer voting"}
    run_id = fingerprint(manifest)
    folder = ROOT / "full_runs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "manifest.json", manifest)
    write_rows(folder / "train_rows.jsonl", train)
    write_rows(folder / "dev_rows.jsonl", dev)
    atomic_json(folder / "data_audit.json", audit)
    atomic_json(folder / "prepared.json", {"inputs": str(inputs), "retriever_model_path": retriever_path,
                                           "student_model_path": student_path})
    tokenizer = AutoTokenizer.from_pretrained(retriever_path)
    mapping = read(inputs / "pool/key_to_index.json")
    prefixes = {}
    for row in rows(inputs / "pool/model_pool.jsonl"):
        tokens = tokenizer(row["text"], truncation=True, max_length=4096)["input_ids"]
        index = mapping[identity(row["text"])]
        key = token_key(tokens)
        if key in prefixes and prefixes[key] != index:
            raise ValueError("The fixed pool has duplicate model-input columns")
        prefixes[key] = index
    if len(prefixes) != 4096:
        raise ValueError("Expected all fixed-pool document prefixes")
    atomic_json(folder / "pool_prefixes.json", prefixes)
    volume.commit()
    return {"status": "prepared", "run_id": run_id, "train_groups": 4753, "dev_groups": 485}


def load_retriever(folder):
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    prepared = read(folder / "prepared.json")
    inputs = Path(prepared["inputs"])
    config = TrainingConfig(**read(inputs / "retriever/metadata.json")["config"])
    tokenizer = AutoTokenizer.from_pretrained(prepared["retriever_model_path"], padding_side="left")
    tokenizer.truncation_side = "right"
    model = AutoModel.from_pretrained(prepared["retriever_model_path"], torch_dtype=torch.float16,
                                      attn_implementation=config.attention)
    model = PeftModel.from_pretrained(model, inputs / "retriever/adapter").merge_and_unload().cuda().eval()
    model.config.use_cache = False
    model.requires_grad_(False)
    return model, tokenizer, config, inputs


@app.function(**resources, gpu=context.baseline.GPU, timeout=4 * 3600)
def label_slice(run_id: str):
    import numpy as np

    started = time.monotonic()
    volume.reload()
    folder, manifest = folder_for(run_id)
    if (folder / "teacher_complete.json").exists():
        return read(folder / "teacher_complete.json")
    model, tokenizer, config, inputs = load_retriever(folder)
    pool = np.concatenate([np.load(inputs / "pool/vectors" / f"{start:06d}.npy")
                           for start in range(0, 4096, 128)])
    if pool.shape != (4096, 1024) or not np.isfinite(pool).all():
        raise ValueError("Incomplete teacher pool vectors")
    prefixes = read(folder / "pool_prefixes.json")
    checked = new = 0
    for split in ("train", "dev"):
        for row in rows(folder / (split + "_rows.jsonl")):
            target = folder / "labels" / split / (fingerprint(row["query_id"]) + ".json")
            if target.exists():
                checked += 1
                continue
            if time.monotonic() - started > 7000:
                report = {"status": "resuming_next_slice", "groups_complete": checked,
                          "new_groups": new, "total_groups": 5238, "elapsed_seconds": time.monotonic() - started}
                atomic_json(folder / "teacher_progress.json", report)
                volume.commit()
                return report
            token_ids = tokenizer(row["documents"], truncation=True, max_length=4096)["input_ids"]
            vector_file = inputs / "document_vectors" / (fingerprint(row["query_id"]) + ".npz")
            cached = None
            if vector_file.exists():
                with np.load(vector_file) as saved:
                    cached = saved["vectors"]
                if cached.shape != (8, 1024) or not np.isfinite(cached).all():
                    raise ValueError("Invalid cached group document vectors")
            extra, group_map = [], []
            local = dict(prefixes)
            for index, ids in enumerate(token_ids):
                key = token_key(ids)
                if key not in local:
                    path = folder / "document_cache" / (key + ".npy")
                    if not path.exists():
                        vector = cached[index] if cached is not None else encode(
                            model, tokenizer, [row["documents"][index]], config.passage_tokens,
                            config.doc_batch_size)[0]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.with_suffix(".part").open("wb") as handle:
                            np.save(handle, vector)
                        path.with_suffix(".part").replace(path)
                    local[key] = len(pool) + len(extra)
                    extra.append(np.load(path))
                group_map.append(local[key])
            vectors = np.concatenate((pool, np.asarray(extra, dtype=np.float32))) if extra else pool
            query_cache = {}

            def score(reasonings):
                texts = [query_text({"query": row["query"], "reasoning": text}, tokenizer,
                                    config.eval_query_tokens)[0] for text in reasonings]
                missing = list(dict.fromkeys(text for text in texts if text not in query_cache))
                if missing:
                    embeddings = encode(model, tokenizer, missing, config.eval_query_tokens,
                                        config.query_batch_size, is_query=True)
                    query_cache.update(zip(missing, embeddings @ vectors.T, strict=True))
                return [query_cache[text] for text in texts]

            result = generate_trajectory(row, score, group_map[0], mode="lookahead", max_pairs=MAX_PAIRS,
                                         max_candidates=100000)
            if any(state["budget_exhausted"] for state in result["states"]):
                raise RuntimeError("A full-run teacher trajectory exceeded its search bound")
            result.update(query_id=row["query_id"], question_id=row["question_id"],
                          document_columns=len(vectors), supplied_document_columns=group_map)
            atomic_json(target, result)
            checked += 1
            new += 1
            report = {"status": "running", "groups_complete": checked, "total_groups": 5238,
                      "new_groups": new, "elapsed_seconds": time.monotonic() - started}
            atomic_json(folder / "teacher_progress.json", report)
            if new % 10 == 0:
                volume.commit()
                print(json.dumps(report), flush=True)
    counts = {}
    for split, expected in (("train", 4753), ("dev", 485)):
        labels = [read(folder / "labels" / split / (fingerprint(row["query_id"]) + ".json"))
                  for row in rows(folder / (split + "_rows.jsonl"))]
        if len(labels) != expected:
            raise ValueError("Full teacher coverage is incomplete")
        states = [state for item in labels for state in item["states"]]
        write_rows(folder / (split + "_states.jsonl"), states)
        counts[split + "_groups"] = len(labels)
        counts[split + "_states"] = len(states)
    result = {"status": "complete", "run_id": run_id, **counts}
    atomic_json(folder / "teacher_complete.json", result)
    atomic_json(folder / "teacher_progress.json", result)
    volume.commit()
    return result


@app.function(**resources, gpu=context.baseline.GPU, timeout=24 * 3600)
def train(run_id: str):
    from filtering.lookahead_student import train_lookahead_student

    volume.reload()
    folder, manifest = folder_for(run_id)
    if (folder / "student_complete.json").exists():
        return read(folder / "student_complete.json")
    teacher = read(folder / "teacher_complete.json")
    if (teacher["train_groups"], teacher["dev_groups"]) != (4753, 485):
        raise ValueError("Complete teacher targets are required before student training")
    prepared = read(folder / "prepared.json")

    def progress(record):
        atomic_json(folder / "training_progress.json", record)
        volume.commit()

    result = train_lookahead_student(rows(folder / "train_states.jsonl"), rows(folder / "dev_states.jsonl"),
                                     folder / "student", model_name=prepared["student_model_path"],
                                     revision=manifest["student_revision"], max_epochs=20, patience=3,
                                     max_pairs=MAX_PAIRS, max_seconds=None, on_epoch=progress)
    if not result["selected_checkpoint_trained"] or result["time_limit_reached"]:
        raise RuntimeError("Refusing to evaluate an untrained or time-limited checkpoint")
    atomic_json(folder / "student_complete.json", result)
    volume.commit()
    return result


@app.function(**resources, gpu=context.baseline.GPU, timeout=7500)
def replay_slice(run_id: str):
    import faiss
    from filtering.lookahead_student import load_filter, select_sentences

    started = time.monotonic()
    volume.reload()
    folder, manifest = folder_for(run_id)
    output = folder / "browsecomp"
    output.mkdir(exist_ok=True)
    if (output / "complete.json").exists():
        return read(output / "complete.json")
    trained = read(folder / "student_complete.json")
    if not trained["selected_checkpoint_trained"]:
        raise ValueError("A trained joint-deletion checkpoint is required")
    student, student_tokenizer = load_filter(trained["best_model"])
    model, tokenizer, config, inputs = load_retriever(folder)
    faiss.omp_set_num_threads(4)
    index = faiss.read_index(str(inputs / "bcp/index/index.faiss"))
    docids = read(inputs / "bcp/index/docids.json")
    if index.ntotal != 100195 or len(set(docids)) != 100195:
        raise ValueError("Full BrowseComp corpus index is required")
    steps = rows(inputs / "bcp/replay_steps.jsonl")
    if len(steps) != 127600:
        raise ValueError("Every BrowseComp search step is required")
    completed = 0
    retention = {"original_sentences": 0, "retained_sentences": 0, "unchanged_searches": 0}
    selection_cache = {}
    for start in range(0, len(steps), 64):
        path = output / f"batch_{start:08d}.json"
        chunk = steps[start:start + 64]
        ids = [step["step_id"] for step in chunk]
        if path.exists():
            saved = read(path)
            if saved["step_ids"] != ids or saved["run_id"] != run_id:
                raise ValueError("Replay checkpoint identity differs")
        else:
            if time.monotonic() - started > 7000:
                result = {"status": "resuming_next_slice", "searches_complete": completed,
                          "searches_total": 127600, "retention": retention}
                atomic_json(output / "progress.json", result)
                volume.commit()
                return result
            original = read(inputs / "bcp/baseline" / path.name)
            if original["step_ids"] != ids:
                raise ValueError("Baseline replay step order changed")
            counts = dict.fromkeys(retention, 0)
            results, filtered, changed = {}, [], []
            selections = {}
            for step in chunk:
                key = (step["query"], step["reasoning"])
                if key not in selection_cache:
                    spans = split_reasoning(step["reasoning"])
                    sentences = [step["reasoning"][a:b] for a, b in spans]
                    selected = select_sentences(student, student_tokenizer, step["query"], sentences)
                    text = rebuild(step["reasoning"], spans, selected["retained_indices"])
                    selection_cache[key] = (text, len(spans), selected)
                text, count, selected = selection_cache[key]
                counts["original_sentences"] += count
                counts["retained_sentences"] += len(selected["retained_indices"])
                selections[step["step_id"]] = {"retained_indices": selected["retained_indices"],
                                               "actions": selected["actions"]}
                formatted = query_text({**step, "reasoning": text}, tokenizer, config.eval_query_tokens)[0]
                raw = query_text(step, tokenizer, config.eval_query_tokens)[0]
                if formatted == raw:
                    results[step["step_id"]] = original["results"][step["step_id"]]
                    counts["unchanged_searches"] += 1
                else:
                    changed.append(step["step_id"])
                    filtered.append(formatted)
            if filtered:
                unique = list(dict.fromkeys(filtered))
                vectors = encode(model, tokenizer, unique, config.eval_query_tokens,
                                 config.query_batch_size, is_query=True)
                scores, positions = index.search(vectors, config.top_k)
                lookup = {text: [{"docid": docids[int(i)], "score": float(value)}
                                 for value, i in zip(values, indices) if i >= 0]
                          for text, values, indices in zip(unique, scores, positions, strict=True)}
                results.update({step_id: lookup[text] for step_id, text in zip(changed, filtered, strict=True)})
            saved = {"run_id": run_id, "step_ids": ids, "results": results,
                     "sentence_counts": counts, "selections": selections}
            atomic_json(path, saved)
            if len(selection_cache) > 4096:
                selection_cache.clear()
        for key in retention:
            retention[key] += saved["sentence_counts"][key]
        completed += len(chunk)
        if start % 640 == 0:
            atomic_json(output / "progress.json", {"status": "running", "searches_complete": completed,
                                                    "searches_total": 127600, "retention": retention})
            volume.commit()
            print(json.dumps({"stage": "browsecomp", "searches_complete": completed}), flush=True)
    # Reuse the historical metric implementation and its complete-coverage checks.
    metric_run = output / "metric_inputs"
    metric_run.mkdir(exist_ok=True)
    import shutil
    for name in ("coverage.json", "qrel_evidence.txt.json", "qrel_golds.txt.json"):
        shutil.copyfile(inputs / "bcp" / name, metric_run / name)
    atomic_json(metric_run / "manifest.json", {"config": read(inputs / "bcp/baseline_manifest.json")["config"]})
    summary = evaluate_replay(metric_run, output, steps)
    if len(summary) != 6 or any(item["questions"] != 830 for item in summary):
        raise ValueError("Incomplete BrowseComp evaluation cannot be called complete")
    baseline = read(inputs / "bcp/baseline/complete.json")["summary"]
    comparison = []
    metrics = ("evidence_recall_5", "evidence_ndcg_10", "gold_recall_5", "trajectory_union_recall_5")
    for result in summary:
        before = next(item for item in baseline if item["agent"] == result["agent"])
        comparison.append({"agent": result["agent"], **{metric: {
            "baseline": before[metric], "filtered": result[metric],
            "difference": result[metric] - before[metric]} for metric in metrics}})
    report = {"status": "complete", "run_id": run_id, "agents": 6, "questions_per_agent": 830,
              "searches": completed, "corpus_documents": 100195, "summary": summary,
              "comparison": comparison, "retention": retention}
    atomic_json(output / "comparison.json", comparison)
    atomic_json(output / "complete.json", report)
    volume.commit()
    return report


@app.function(image=image, volumes={"/data": volume}, cpu=(0.125, 0.125), memory=(512, 1024),
              timeout=24 * 3600, retries=0, max_containers=1, scaledown_window=2)
def pipeline(bundle_id: str, expected_workspace: str):
    state = {"status": "running", "bundle_id": bundle_id, "workspace": expected_workspace}
    root = ROOT / "full_launches" / bundle_id
    root.mkdir(parents=True, exist_ok=True)

    def persist(stage):
        volume.reload()
        state["stage"] = stage
        atomic_json(root / "pipeline_report.json", state)
        if "run_id" in state:
            atomic_json(ROOT / "full_runs" / state["run_id"] / "pipeline_report.json", state)
        volume.commit()
        print(json.dumps({k: v for k, v in state.items() if not isinstance(v, dict)}), flush=True)

    try:
        persist("full_input_preparation")
        state.update(prepare.remote(bundle_id, expected_workspace))
        state["status"] = "running"
        persist("full_teacher_targets")
        while True:
            result = label_slice.remote(state["run_id"])
            state["teacher"] = result
            persist("full_teacher_targets")
            if result["status"] == "complete":
                break
            if result.get("new_groups", 0) == 0:
                raise RuntimeError("Teacher labeling made no progress")
        persist("full_student_training")
        state["student"] = train.remote(state["run_id"])
        persist("full_browsecomp_evaluation")
        previous = -1
        while True:
            result = replay_slice.remote(state["run_id"])
            state["evaluation"] = result
            persist("full_browsecomp_evaluation")
            if result["status"] == "complete":
                break
            current = result["searches_complete"]
            if current <= previous:
                raise RuntimeError("BrowseComp replay made no progress")
            previous = current
        state["status"] = "complete"
        persist("complete")
        return state
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error))
        persist("failed")
        raise
