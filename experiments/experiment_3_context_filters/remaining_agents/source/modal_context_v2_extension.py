"""Restore verified Baseline 4 inputs and finish Experiment 3's remaining agents.

Import from the isolated historical checkout used by Experiment 3. The evaluator
and all three classifier checkpoints remain unchanged.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import modal
import modal_filtering_context_v2 as worker
from agentir_config import MODEL_ID, REVISIONS, atomic_json, fingerprint
from agentir_workload import completed_adapter

HERE = Path(__file__).resolve().parent
WORKSPACE = "manikantaganeni"
BUNDLE_ID = "7bc47b0ee129968afb46"
FULL_RUN_ID = "e9b15d1c0f75fb700129"
BASELINE_RUN_ID = "10200950ca96b1ec4d6b"
WORKER_SHA256 = "2d622982498f2534c79c89b17139326da8afabf9d374107be73c19eb7bc9eba5"
ADAPTER_SHA256 = "03e992bc5361f075b0279ec2466e2e7bff6fee052b28d3e8e1736ac537e4f733"
AGENTS = ("qwen35-35b-a3b", "ds4pro", "kimi26", "glm51")
CLASSIFIERS = {"bce": "bba85515da87249e507b", "pairwise": "35624909bfe88bb5a9e9",
               "hybrid": "c3cd045e57920f850b30"}
COHORT_ID = fingerprint({"agents": list(AGENTS)})
SOURCE_ROOT = Path("/source/context_drop_stop")
REPORT_ROOT = Path(worker.base.ROOT) / "filtering" / BASELINE_RUN_ID / "extensions" / COHORT_ID

app = worker.app
image = worker.image.add_local_file(str(HERE / "modal_context_v2_extension.py"),
                                    "/root/modal_context_v2_extension.py")
image = image.add_local_file(str(HERE / "merge_context_v2_extension.py"),
                             "/root/merge_context_v2_extension.py")
image = image.add_local_file(str(HERE / "filtering/context_v2_control_alignment.py"),
                             "/root/filtering/context_v2_control_alignment.py")
image = image.add_local_dir(str(HERE.parent / "experiments/experiment_3_context_filters"),
                            "/root/experiment3_original_two")
source_volume = modal.Volume.from_name("ir646-context-drop-stop", create_if_missing=False)


def _read(path):
    return json.loads(Path(path).read_text())


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return {"bytes": Path(path).stat().st_size, "sha256": value.hexdigest()}


def _copy(source, destination, expected=None):
    """Reuse verified files; otherwise copy and verify before replacing."""
    source, destination = Path(source), Path(destination)
    expected = expected or _digest(source)
    if destination.is_file() and _digest(destination) == expected:
        return False
    if _digest(source) != expected:
        raise ValueError(f"Source input checksum changed: {source.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    with source.open("rb") as incoming, temporary.open("wb") as outgoing:
        shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
    if _digest(temporary) != expected:
        raise ValueError(f"Transferred input checksum differs: {destination.name}")
    temporary.replace(destination)
    return True


def _workspace(expected):
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if expected != WORKSPACE or workspace.name != expected:
        raise ValueError("Experiment 3 extension must run in the authorized new workspace")
    return workspace.name


def _validate_evaluator():
    if worker._sha256(worker.__file__) != WORKER_SHA256:
        raise ValueError("Restore the unchanged Experiment 3 evaluator")
    actual = {name: worker._classifier_details(name)[2] for name in worker.VARIANTS}
    if actual != CLASSIFIERS:
        raise ValueError("Experiment 3 classifier checkpoints changed")
    if worker.selected_agents(",".join(AGENTS)) != list(AGENTS):
        raise ValueError("The remaining-agent order changed")
    return actual


@app.function(image=image, volumes={"/data": worker.base.volume,
                                   "/source": source_volume.with_mount_options(read_only=True)},
              cpu=(2, 2), memory=(4096, 4096), timeout=7200, retries=0,
              max_containers=1, scaledown_window=2)
def bootstrap(expected_workspace: str):
    """Copy the already-transferred complete baseline into the original layout."""
    _workspace(expected_workspace)
    classifiers = _validate_evaluator()
    worker.base.volume.reload()
    inputs = SOURCE_ROOT / "full_inputs" / BUNDLE_ID
    transfer = _read(inputs / "full_manifest.json")
    if fingerprint(transfer) != BUNDLE_ID or transfer["baseline_run_id"] != BASELINE_RUN_ID:
        raise ValueError("The complete transfer bundle identifies a different baseline")
    if transfer["teacher_adapter_sha256"] != ADAPTER_SHA256:
        raise ValueError("The transferred adapter differs from Baseline 4")
    files = transfer["files"]
    run = Path(worker.base.ROOT) / "experiments" / BASELINE_RUN_ID
    copies = reused = 0

    def transfer_file(name, destination):
        nonlocal copies, reused
        changed = _copy(inputs / name, destination, files[name])
        copies += changed
        reused += not changed

    transfer_file("bcp/baseline_manifest.json", run / "manifest.json")
    baseline = worker.validate_run(run)
    if baseline["model"] != MODEL_ID or baseline["revisions"][MODEL_ID] != REVISIONS[MODEL_ID]:
        raise ValueError("The baseline Qwen model revision differs")
    for name in ("coverage.json", "qrel_evidence.txt.json", "qrel_golds.txt.json",
                 "replay_steps.jsonl", "replay_complete.json"):
        transfer_file("bcp/" + name, run / name)

    index_info = _read(inputs / "bcp/index/complete.json")
    if index_info["documents"] != 100195 or index_info["adapter_sha256"] != ADAPTER_SHA256:
        raise ValueError("A complete Baseline 4 corpus index is required")
    index_dir = run / "indexes" / index_info["signature"]
    for name in ("index.faiss", "docids.json", "complete.json"):
        transfer_file("bcp/index/" + name, index_dir / name)
    atomic_json(run / "index_latest.json", {"path": str(index_dir), "adapter_sha256": ADAPTER_SHA256})

    prepared_replay = _read(run / "replay_complete.json")
    steps_sha = prepared_replay["coverage_sha256"]
    if _digest(run / "replay_steps.jsonl")["sha256"] != steps_sha:
        raise ValueError("Replay source bytes changed")
    replay_id = fingerprint({"run_id": BASELINE_RUN_ID, "adapter": ADAPTER_SHA256, "steps": steps_sha})
    replay_dir = run / "replays" / replay_id
    for name in sorted(files):
        if name.startswith("bcp/baseline/"):
            transfer_file(name, replay_dir / name.removeprefix("bcp/baseline/"))
    expected_batches = {f"batch_{start:08d}.json" for start in range(0, 127600, 64)}
    if not expected_batches <= {path.name for path in replay_dir.glob("batch_*.json")}:
        raise ValueError("The transferred baseline search batches are incomplete")

    adapter_dir = run / "training/final_adapter"
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        transfer_file("retriever/adapter/" + name, adapter_dir / name)
    atomic_json(run / "training/training_complete.json", {
        "status": "complete", "adapter_path": str(adapter_dir), "copied_from_baseline": BASELINE_RUN_ID,
        "adapter_sha256": ADAPTER_SHA256, "note": "Copied completed Baseline 4; no retraining performed."})
    if completed_adapter(run)[1] != ADAPTER_SHA256:
        raise ValueError("Completed adapter checksum differs")

    full_prepared = _read(SOURCE_ROOT / "full_runs" / FULL_RUN_ID / "prepared.json")
    snapshot = Path(full_prepared["retriever_model_path"])
    expected_prefix = Path("/data/context_drop_stop/cache/huggingface/models--Qwen--Qwen3-Embedding-0.6B/snapshots")
    if snapshot.parent != expected_prefix or snapshot.name != REVISIONS[MODEL_ID]:
        raise ValueError("The source public-model cache is not the pinned Qwen snapshot")
    source_model = Path("/source") / snapshot.relative_to("/data")
    target_model = Path(worker.base.ROOT) / "cache/experiment3_qwen_base" / snapshot.name
    model_files = [path for path in source_model.iterdir() if path.is_file()]
    if not any(path.suffix == ".safetensors" for path in model_files):
        raise ValueError("The pinned public-model cache is incomplete")
    for path in sorted(model_files):
        changed = _copy(path.resolve(), target_model / path.name)
        copies += changed
        reused += not changed
    atomic_json(run / "prepared.json", {"model_path": str(target_model),
                                         "source_bundle_id": BUNDLE_ID})

    counts, unique_steps = Counter(), set()
    with (run / "replay_steps.jsonl").open() as handle:
        for line in handle:
            step = json.loads(line)
            counts[step["agent"]] += 1
            unique_steps.add(step["step_id"])
    if sum(counts.values()) != 127600 or len(unique_steps) != 127600:
        raise ValueError("The full baseline replay is incomplete")
    coverage = _read(run / "coverage.json")
    if len({(item["agent"], item["qid"]) for item in coverage}) != 4980:
        raise ValueError("The full baseline question coverage is incomplete")
    if any(sum(item["agent"] == agent for item in coverage) != 830 for agent in worker.AGENTS):
        raise ValueError("Every baseline agent must have all 830 questions")
    baseline_summary = _read(replay_dir / "complete.json")["summary"]
    selected = [item for item in baseline_summary if item["agent"] in AGENTS]
    if len(selected) != 4 or any(item["questions"] != 830 or item["searches"] != counts[item["agent"]]
                                 for item in selected):
        raise ValueError("The remaining-agent baseline summary is incomplete")
    if sum(counts[agent] for agent in AGENTS) != 80861:
        raise ValueError("Expected exactly 80,861 remaining-agent searches per filter")
    corpus = set(_read(index_dir / "docids.json"))
    if len(corpus) != 100195:
        raise ValueError("The corpus document identifiers are incomplete")
    for name in ("qrel_evidence.txt.json", "qrel_golds.txt.json"):
        if not set().union(*(set(ids) for ids in _read(run / name).values())) <= corpus:
            raise ValueError("Relevance documents are missing from the corpus")
    report = {"status": "complete", "workspace": expected_workspace, "baseline_run_id": BASELINE_RUN_ID,
              "source_bundle_id": BUNDLE_ID, "worker_sha256": WORKER_SHA256,
              "classifiers": classifiers, "selected_agents": list(AGENTS), "keep_percent": 50,
              "questions_per_agent": 830, "searches_per_filter": 80861,
              "copied_files": copies, "reused_files": reused,
              "extension_source_sha256": worker._sha256(__file__), "baseline_run_path": str(run)}
    atomic_json(REPORT_ROOT / "bootstrap_report.json", report)
    worker.base.volume.commit()
    print(json.dumps(report), flush=True)
    return report


@app.function(image=image, volumes={"/data": worker.base.volume}, cpu=(4, 4),
              memory=(32768, 32768), gpu=worker.base.GPU, timeout=1200, retries=0,
              max_containers=1, scaledown_window=2)
def align_controls(expected_workspace: str):
    """Validate raw controls with their original encoder and FAISS batch boundaries."""
    import faiss
    from filtering.context_v2_control_alignment import align_control_batches

    _workspace(expected_workspace)
    worker.base.volume.reload()
    contexts = {variant: worker._context(BASELINE_RUN_ID, 100, variant, ",".join(AGENTS))
                for variant in worker.VARIANTS}
    run, adapter, index_dir, raw_dir, steps, common, _ = contexts["bce"]
    starts = worker._sample_starts(steps)
    required = {step["_raw_batch_start"] for start in starts for step in steps[start:start + 64]}
    original_batches = {start: [] for start in required}
    with (run / "replay_steps.jsonl").open() as handle:
        for position, line in enumerate(handle):
            start = position // 64 * 64
            if start in original_batches:
                original_batches[start].append(json.loads(line))
    faiss.omp_set_num_threads(4)
    index = faiss.read_index(str(index_dir / "index.faiss"))
    docids = worker._read(index_dir / "docids.json")
    model, tokenizer, config = worker.load_encoder(run, adapter)
    verified, maximum_difference = {}, 0.0

    def score_original(start, chunk):
        formatted = [worker.query_text(step, tokenizer, config.eval_query_tokens) for step in chunk]
        texts = [value[0] for value in formatted]
        unique = list(dict.fromkeys(texts))
        vectors = worker.encode(model, tokenizer, unique, config.eval_query_tokens,
                                config.query_batch_size, is_query=True)
        scores, positions = index.search(vectors, config.top_k)
        lookup = {text: [{"docid": docids[int(i)], "score": float(value)}
                         for value, i in zip(values, indices) if i >= 0]
                  for text, values, indices in zip(unique, scores, positions, strict=True)}
        return {"step_ids": [step["step_id"] for step in chunk],
                "results": {step["step_id"]: lookup[text] for step, text in zip(chunk, texts, strict=True)},
                "clipped_by_step": {step["step_id"]: bool(value[1])
                                    for step, value in zip(chunk, formatted, strict=True)}}

    def check_original(start, fresh):
        nonlocal maximum_difference
        original = worker._read(raw_dir / f"batch_{start:08d}.json")
        worker._check_control(fresh, original)
        delta = max(abs(actual["score"] - expected["score"])
                    for sid in fresh["step_ids"]
                    for actual, expected in zip(fresh["results"][sid], original["results"][sid], strict=True))
        maximum_difference = max(maximum_difference, delta)
        verified[start] = {**fresh, "maximum_score_difference": delta}

    batches = align_control_batches(steps, starts, original_batches, score_original, check_original)
    for variant, context in contexts.items():
        selected = context[4]
        if [step["step_id"] for step in selected] != [step["step_id"] for step in steps]:
            raise ValueError("Control agent coverage differs between variants")
        folder = worker._result_dir(context[5], 100)
        for start, batch in batches.items():
            saved = {**batch, "signature": folder.name}
            worker._check_control(saved, worker._raw_batch(raw_dir, steps[start:start + 64]))
            atomic_json(folder / f"batch_{start:08d}.json", saved)
    for start, batch in verified.items():
        atomic_json(REPORT_ROOT / "control_alignment" / f"original_batch_{start:08d}.json", batch)
    report = {"status": "complete", "original_batches_checked": sorted(verified),
              "selected_sample_batches": sorted(batches),
              "selected_sample_searches": sum(len(batch["step_ids"]) for batch in batches.values()),
              "maximum_score_difference": maximum_difference, "score_tolerance_unchanged": 1e-4,
              "worker_sha256": WORKER_SHA256,
              "alignment_source_sha256": worker._sha256(HERE / "filtering/context_v2_control_alignment.py"),
              "method": "Fresh original global encoder/FAISS batches; original strict checks; no copied baseline hits"}
    atomic_json(REPORT_ROOT / "control_alignment.json", report)
    worker.base.volume.commit()
    print(json.dumps(report), flush=True)
    return report


@app.function(image=image, volumes={"/data": worker.base.volume}, cpu=(2, 2),
              memory=(4096, 4096), timeout=3600, retries=0,
              max_containers=1, scaledown_window=2)
def finalize(result):
    """Validate and combine the four new agents with the two archived agents."""
    from merge_context_v2_extension import merge_experiment

    worker.base.volume.reload()
    if result["status"] != "complete" or result["selected_agents"] != list(AGENTS):
        raise ValueError("Complete remaining-agent results are required before merging")
    output = Path(worker.base.ROOT) / "experiment3_remaining4" / COHORT_ID
    family = output / "family"
    shutil.copytree("/root/experiment3_original_two", family, dirs_exist_ok=True)
    for variant in worker.VARIANTS:
        stages = result["variants"][variant]
        full, control = stages["full"], stages["control"]
        if full["status"] != "complete" or full["searches_checked"] != 80861:
            raise ValueError("Every variant must complete all remaining search calls")
        destination = family / "remaining_agents" / variant
        remote = Path("/data") / full["volume_results_dir"].lstrip("/")
        for name in ("complete.json", "question_metrics.csv", "summary_by_agent.csv",
                     "comparison_by_agent.csv"):
            _copy(remote / name, destination / "results" / name)
        atomic_json(destination / "run_report.json", full)
        atomic_json(destination / "control_report.json", control)
        atomic_json(destination / "sample_report.json", stages["sample"])
        experiment = _read(family / variant / "experiment.json")
        experiment.update(name=f"Context v2 {variant}, remaining four agents, fixed50%",
                          selected_agents=list(AGENTS), cohort_id=COHORT_ID,
                          expected_searches=80861, searches_checked=80861,
                          expected_question_agent_rows=3320, question_agent_rows=3320,
                          volume_results_dir=full["volume_results_dir"], status="complete")
        atomic_json(destination / "experiment.json", experiment)
    run = Path(worker.base.ROOT) / "experiments" / BASELINE_RUN_ID
    replay = _read(run / "replay_complete.json")
    replay_id = fingerprint({"run_id": BASELINE_RUN_ID, "adapter": ADAPTER_SHA256,
                             "steps": replay["coverage_sha256"]})
    merged = merge_experiment(family, expected_questions=830, expected_total_searches=127600,
                              baseline_questions_path=run / "replays" / replay_id / "question_metrics.csv",
                              checkpoint_root=worker.CLASSIFIER_ROOT)
    merged.update(workspace=WORKSPACE, cohort_id=COHORT_ID,
                  original_agents=["tongyi-dr", "gpt-oss-120b-high"],
                  completed_agents=list(AGENTS), worker_sha256=WORKER_SHA256)
    atomic_json(output / "merge_complete.json", merged)
    worker.base.volume.commit()
    print(json.dumps(merged), flush=True)
    return merged


@app.function(image=image, volumes={"/data": worker.base.volume}, cpu=(0.125, 0.125),
              memory=(512, 1024), timeout=12 * 3600, retries=0,
              max_containers=1, scaledown_window=2)
def extension_pipeline(expected_workspace: str):
    """Restore inputs, then run all original control/sample/full stages detached."""
    _workspace(expected_workspace)
    state = {"status": "running", "workspace": expected_workspace, "experiment": 3,
             "selected_agents": list(AGENTS), "variants": list(worker.VARIANTS),
             "keep_percent": 50, "baseline_run_id": BASELINE_RUN_ID,
             "cohort_id": COHORT_ID, "worker_sha256": WORKER_SHA256,
             "extension_source_sha256": worker._sha256(__file__)}

    def persist(stage):
        worker.base.volume.reload()
        state["stage"] = stage
        atomic_json(REPORT_ROOT / "extension_pipeline.json", state)
        worker.base.volume.commit()
        print(json.dumps({key: state[key] for key in ("status", "stage", "workspace", "cohort_id")}), flush=True)

    try:
        persist("baseline_input_restore")
        state["bootstrap"] = bootstrap.remote(expected_workspace)
        persist("original_batch_control_alignment")
        state["control_alignment"] = align_controls.remote(expected_workspace)
        persist("original_three_filter_evaluation")
        result = worker.run_pipeline.remote(BASELINE_RUN_ID, "all", 50, 3600, ",".join(AGENTS))
        if result["status"] != "complete" or result["selected_agents"] != list(AGENTS):
            raise RuntimeError("The remaining-agent Experiment 3 pipeline is incomplete")
        for variant in worker.VARIANTS:
            if result["variants"][variant]["full"]["searches_checked"] != 80861:
                raise RuntimeError("Every filter must cover all 80,861 remaining-agent searches")
        state["evaluation"] = result
        persist("combining_all_six_agents")
        state["combined"] = finalize.remote(result)
        state["status"] = "complete"
        persist("complete")
        return state
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error))
        persist("failed")
        raise
