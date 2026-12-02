"""Apply the contrastively trained MiniLM sentence filter to the Baseline 4 replay on Modal."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import time
from pathlib import Path

import modal
import pysbd

import modal_agentir as base
from agentir_config import AGENTS, EXPECTED_DOCUMENTS, EXPECTED_SEARCHES, atomic_json, fingerprint, validate_run
from agentir_workload import completed_adapter, encode, evaluate, load_encoder, query_text

HERE = Path(__file__).resolve().parent
BASELINE_RUN_ID = "10200950ca96b1ec4d6b"
CLASSIFIER = Path("/root/sentence_filter_contrastive_l6")
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt")
METRICS = ("evidence_recall_5", "evidence_ndcg_10", "gold_recall_5", "trajectory_union_recall_5")
_SEGMENTER = pysbd.Segmenter(language="en", clean=False)
_WORD = re.compile(r"\S+")
MIN_WORDS, MAX_WORDS = 4, 80
if pysbd.__version__ != "0.3.4":
    raise ValueError("Install pysbd==0.3.4 to preserve the trained sentence splitter")

app = modal.App("ir646-filtering-contrastive")
image = (
    base.image.add_local_python_source("pysbd")
    .add_local_file(str(HERE / "modal_filtering_contrastive.py"), "/root/modal_filtering_contrastive.py")
    .add_local_dir(str(HERE.parent / "model" / "sentence_filter_contrastive_l6"), str(CLASSIFIER))
)
resources = dict(image=image, volumes={"/data": base.volume}, cpu=(4, 4),
                 memory=(32768, 32768), retries=0, max_containers=1, scaledown_window=2)


# Same character-span splitter/rebuilder as the supplied labeling notebook.
def _n_words(text):
    return len(text.split())


def _segment_line(text, offset):
    spans, cursor = [], 0
    for seg in _SEGMENTER.segment(text):
        seg = seg.strip()
        if not seg:
            continue
        start = text.find(seg, cursor)
        if start < 0:
            start = cursor
            seg = text[cursor:].strip()
            if not seg:
                break
            start = text.find(seg, cursor)
        end = start + len(seg)
        spans.append([offset + start, offset + end])
        cursor = end
    return spans


def _merge_short(spans, text):
    merged = []
    for span in spans:
        if merged and _n_words(text[merged[-1][0]:merged[-1][1]]) < MIN_WORDS:
            merged[-1][1] = span[1]
        else:
            merged.append(list(span))
    if len(merged) > 1 and _n_words(text[merged[-1][0]:merged[-1][1]]) < MIN_WORDS:
        last = merged.pop()
        merged[-1][1] = last[1]
    return merged


def _cut_long(span, text):
    words = [(m.start(), m.end()) for m in _WORD.finditer(text, span[0], span[1])]
    if len(words) <= MAX_WORDS:
        return [span]
    n_chunks = -(-len(words) // MAX_WORDS)
    size = -(-len(words) // n_chunks)
    return [[words[i][0], words[min(i + size, len(words)) - 1][1]]
            for i in range(0, len(words), size)]


def split_reasoning(reasoning):
    spans = []
    for match in re.finditer(r"[^\n]+", reasoning):
        line = match.group()
        if not line.strip():
            continue
        for span in _merge_short(_segment_line(line, match.start()), reasoning):
            spans.extend(_cut_long(span, reasoning))
    return spans


def rebuild(reasoning, spans, keep):
    keep = sorted(set(keep))
    parts = []
    for n, i in enumerate(keep):
        if n:
            prev = keep[n - 1]
            gap = reasoning[spans[prev][1]:spans[i][0]]
            parts.append(gap if i == prev + 1 else "\n" if "\n" in gap else " ")
        parts.append(reasoning[spans[i][0]:spans[i][1]])
    return "".join(parts)


def policy_key(keep_percent, score_threshold=None):
    if score_threshold is None:
        return f"keep_{keep_percent:03d}"
    return "threshold_" + str(float(score_threshold)).replace(".", "p")


def selection_rule(keep_percent, score_threshold=None):
    if score_threshold is not None:
        if keep_percent != 100 or not 0 < score_threshold < 1:
            raise ValueError("Use only a score threshold between 0 and 1; leave keep_percent=100")
        return {"score_threshold": float(score_threshold)}
    if keep_percent not in {25, 50, 75, 100}:
        raise ValueError("Choose keep_percent 25, 50, 75, or 100 (control)")
    return {"keep_percent": keep_percent}


def filter_reasoning(reasoning, spans, scores, keep_percent=100, score_threshold=None):
    selection_rule(keep_percent, score_threshold)
    if score_threshold is None and (keep_percent == 100 or len(spans) <= 1):
        return reasoning
    if len(scores) != len(spans) or not all(math.isfinite(s) for s in scores):
        raise ValueError("Classifier scores do not match the sentence spans")
    if score_threshold is not None:
        cutoff = math.log(score_threshold / (1 - score_threshold))
        keep = [i for i, score in enumerate(scores) if score >= cutoff]
        if len(keep) == len(spans):
            return reasoning
    else:
        k = max(1, round(len(spans) * keep_percent / 100))
        keep = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return rebuild(reasoning, spans, keep)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _result_dir(common, keep_percent, score_threshold=None):
    rule = selection_rule(keep_percent, score_threshold)
    return Path(base.ROOT) / "filtering" / common["run_id"] / "results" / fingerprint({**common, **rule})


def _context(run_id, keep_percent):
    if keep_percent not in {25, 50, 75, 100}:
        raise ValueError("Choose keep_percent 25, 50, 75, or 100 (control)")
    base.volume.reload()
    run = Path(base.ROOT) / "experiments" / run_id
    validate_run(run)
    for name in ("coverage.json", "qrel_evidence.txt.json", "qrel_golds.txt.json"):
        if not (run / name).is_file():
            raise ValueError(f"Missing baseline evaluation file: {name}")
    model_path = Path(_read(run / "prepared.json")["model_path"])
    if not (model_path / "config.json").is_file() or not list(model_path.glob("*.safetensors")):
        raise ValueError("The pinned Qwen base model is missing from the Modal cache")
    adapter, checksum = completed_adapter(run)
    pointer = _read(run / "index_latest.json")
    index_dir = Path(pointer["path"])
    index = _read(index_dir / "complete.json")
    if pointer["adapter_sha256"] != checksum or index["adapter_sha256"] != checksum:
        raise ValueError("The corpus index belongs to a different Qwen adapter")
    if index["documents"] != EXPECTED_DOCUMENTS:
        raise ValueError("The corpus index is incomplete")
    prepared = _read(run / "replay_complete.json")
    digest, steps = hashlib.sha256(), []
    with (run / "replay_steps.jsonl").open("rb") as handle:
        for line in handle:
            digest.update(line)
            steps.append(json.loads(line))
    if digest.hexdigest() != prepared["coverage_sha256"]:
        raise ValueError("Raw replay inputs changed after preparation")
    if len(steps) != EXPECTED_SEARCHES or len({s["step_id"] for s in steps}) != len(steps):
        raise ValueError("Expected all 127600 unique baseline search steps")
    original = fingerprint({"run_id": run_id, "adapter": checksum, "steps": digest.hexdigest()})
    raw_dir = run / "replays" / original
    baseline_summary = _read(raw_dir / "complete.json")["summary"]
    classifier_id = fingerprint({name: _sha256(CLASSIFIER / name) for name in MODEL_FILES})
    common = {"run_id": run_id, "adapter": checksum, "index": index["signature"],
              "steps": digest.hexdigest(), "classifier_id": classifier_id,
              "worker_sha256": _sha256(__file__)}
    return run, adapter, index_dir, raw_dir, steps, common, baseline_summary


def _load_classifier(device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER, local_files_only=True)
    return model.to(device).eval(), tokenizer


def _predict(model, tokenizer, pairs, device):
    import torch
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
    scores = [0.0] * len(pairs)
    with torch.inference_mode():
        for start in range(0, len(order), 256):
            ids = order[start:start + 256]
            tokens = tokenizer([pairs[i][0] for i in ids], [pairs[i][1] for i in ids],
                               truncation="only_second", max_length=512,
                               padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**tokens).logits[:, 0]
            values = logits.float().cpu().tolist()
            for i, value in zip(ids, values, strict=True):
                if not math.isfinite(value):
                    raise ValueError("Non-finite classifier score")
                scores[i] = value
    return scores


def _sample_starts(steps):
    starts = set()
    for agent in AGENTS:
        positions = [i for i, s in enumerate(steps) if s["agent"] == agent]
        starts.add(positions[len(positions) // 2] // 64 * 64)
    starts.add(max(range(len(steps)), key=lambda i: len(steps[i]["reasoning"])) // 64 * 64)
    return sorted(starts)


def _check_control(saved, original):
    _check_hits(saved, saved["step_ids"])
    _check_hits(original, saved["step_ids"])
    if saved["step_ids"] != original["step_ids"]:
        raise ValueError("Control does not use the original complete search batch")
    for sid in saved["step_ids"]:
        actual, expected = saved["results"][sid], original["results"][sid]
        if [h["docid"] for h in actual] != [h["docid"] for h in expected]:
            raise ValueError(f"Control ranking differs from Baseline 4 at {sid}")
        if any(abs(a["score"] - b["score"]) > 1e-4 for a, b in zip(actual, expected, strict=True)):
            raise ValueError(f"Control scores differ from Baseline 4 at {sid}")


def _check_hits(saved, step_ids):
    if saved["step_ids"] != step_ids or set(saved["results"]) != set(step_ids):
        raise ValueError("Replay results do not match the expected search steps")
    for hits in saved["results"].values():
        if len(hits) != 10 or len({h["docid"] for h in hits}) != 10:
            raise ValueError("Each search must have ten unique ranked documents")
        if not all(math.isfinite(h["score"]) for h in hits):
            raise ValueError("Replay contains non-finite retrieval scores")


@app.function(**resources, timeout=600)
def inspect_run(run_id: str = BASELINE_RUN_ID, keep_percent: int = 100):
    _, _, index_dir, _, steps, common, baseline_summary = _context(run_id, keep_percent)
    if not (index_dir / "index.faiss").is_file() or not (index_dir / "docids.json").is_file():
        raise ValueError("The trained corpus index files are missing")
    model, tokenizer = _load_classifier("cpu")
    lengths = tokenizer(list(dict.fromkeys(s["query"] for s in steps)), add_special_tokens=False,
                        return_length=True, padding=False, truncation=False)["length"]
    max_query_tokens = max(lengths, default=0)
    if max_query_tokens + tokenizer.num_special_tokens_to_add(pair=True) >= 512:
        raise ValueError("A replay query leaves no document-token budget at the classifier's 512-token limit")
    scores = _predict(model, tokenizer, [("LoRA adaptation", "LoRA updates low-rank matrices."),
                                        ("LoRA adaptation", "This sentence describes a weather forecast.")], "cpu")
    folder = _result_dir(common, keep_percent)
    return {**common, "status": "ready", "keep_percent": keep_percent,
            "volume_results_dir": str(folder).removeprefix("/data"),
            "classifier_layers": model.config.num_hidden_layers, "classifier_smoke_scores": scores,
            "max_query_tokens": max_query_tokens,
            "searches_total": len(steps), "sample_searches": sum(len(steps[s:s + 64]) for s in _sample_starts(steps)),
            "baseline_summary": baseline_summary}


@app.function(**resources, gpu=base.GPU, timeout=4500)
def replay(mode: str, run_id: str, keep_percent: int, seconds: int, score_threshold: float | None = None):
    import faiss
    started = time.perf_counter()
    if mode not in {"sample", "full"} or not 120 <= seconds <= 3600:
        raise ValueError("Use sample/full with 120 to 3600 seconds per invocation")
    rule = selection_rule(keep_percent, score_threshold)
    is_control = keep_percent == 100 and score_threshold is None
    run, adapter, index_dir, raw_dir, steps, common, baseline_summary = _context(run_id, keep_percent)
    folder = _result_dir(common, keep_percent, score_threshold)
    if not is_control:
        control_path = _result_dir(common, 100) / "sample_report.json"
        if not control_path.is_file():
            raise ValueError("First complete the current 100% keep control")
        control = _read(control_path)
        if control["status"] != "sample_complete" or not control["control_verified"]:
            raise ValueError("First complete the current 100% keep control")
    if mode == "full" and (folder / "complete.json").exists():
        return _read(folder / "complete.json")
    folder.mkdir(parents=True, exist_ok=True)
    score_dir = Path(base.ROOT) / "filtering" / run_id / "scores" / fingerprint(common)
    score_dir.mkdir(parents=True, exist_ok=True)
    print(f"Filtering results: {str(folder).removeprefix('/data')}", flush=True)
    index = faiss.read_index(str(index_dir / "index.faiss"))
    docids = _read(index_dir / "docids.json")
    if index.ntotal != EXPECTED_DOCUMENTS or len(set(docids)) != EXPECTED_DOCUMENTS:
        raise ValueError("Unexpected corpus index size")
    faiss.omp_set_num_threads(4)
    model, tokenizer, config = load_encoder(run, adapter)
    classifier, classifier_tokenizer = None, None
    starts = _sample_starts(steps) if mode == "sample" else range(0, len(steps), 64)
    setup_seconds = time.perf_counter() - started
    new_searches, processing_seconds, checked = 0, 0.0, 0
    retention = dict.fromkeys(("original_sentences", "retained_sentences", "nonempty_steps", "newly_empty_steps"), 0)
    status = "sample_complete" if mode == "sample" else "complete"
    for start in starts:
        chunk = steps[start:start + 64]
        ids = [s["step_id"] for s in chunk]
        path = folder / f"batch_{start:08d}.json"
        if path.exists():
            saved = _read(path)
            if saved["signature"] != folder.name or saved["step_ids"] != ids:
                raise ValueError("Cached filtered replay batch does not match these inputs")
            _check_hits(saved, ids)
        else:
            if time.perf_counter() > started + seconds - 30:
                status = "paused_at_time_limit"
                break
            begin = time.perf_counter()
            filtered = chunk
            if not is_control:
                scores_path = score_dir / f"batch_{start:08d}.json"
                if scores_path.exists():
                    scored = _read(scores_path)
                    if scored["signature"] != score_dir.name or scored["step_ids"] != ids:
                        raise ValueError("Cached classifier scores do not match these inputs")
                else:
                    if classifier is None:
                        classifier, classifier_tokenizer = _load_classifier("cuda")
                    spans = [split_reasoning(s["reasoning"]) for s in chunk]
                    for step, ss in zip(chunk, spans, strict=True):
                        if rebuild(step["reasoning"], ss, range(len(ss))) != step["reasoning"].strip():
                            raise ValueError(f"Sentence reconstruction failed at {step['step_id']}")
                    pairs = [(s["query"], s["reasoning"][a:b]) for s, ss in zip(chunk, spans, strict=True) for a, b in ss]
                    values = iter(_predict(classifier, classifier_tokenizer, pairs, "cuda"))
                    scored = {"signature": score_dir.name, "step_ids": ids, "spans": spans,
                              "scores": [[next(values) for _ in ss] for ss in spans]}
                    atomic_json(scores_path, scored)
                filtered = [{**s, "reasoning": filter_reasoning(s["reasoning"], ss, scores, keep_percent, score_threshold)}
                            for s, ss, scores in zip(chunk, scored["spans"], scored["scores"], strict=True)]
                sentence_counts = {
                    "original_sentences": sum(map(len, scored["spans"])),
                    "retained_sentences": sum(
                        sum(score >= math.log(score_threshold / (1 - score_threshold)) for score in scores)
                        if score_threshold is not None else max(1, round(len(ss) * keep_percent / 100)) if ss else 0
                        for ss, scores in zip(scored["spans"], scored["scores"], strict=True)),
                    "nonempty_steps": sum(bool(ss) for ss in scored["spans"]),
                    "newly_empty_steps": sum(bool(ss) and not step["reasoning"].strip()
                                             for ss, step in zip(scored["spans"], filtered, strict=True)),
                }
            formatted = [query_text(s, tokenizer, config.eval_query_tokens) for s in filtered]
            texts = [value[0] for value in formatted]
            unique = list(dict.fromkeys(texts))
            vectors = encode(model, tokenizer, unique, config.eval_query_tokens, config.query_batch_size, is_query=True)
            scores, positions = index.search(vectors, config.top_k)
            ranked = [[{"docid": docids[int(i)], "score": float(v)} for v, i in zip(ss, pp) if i >= 0]
                      for ss, pp in zip(scores, positions)]
            lookup = dict(zip(unique, ranked))
            saved = {"signature": folder.name, "step_ids": ids,
                     "clipped_reasonings": sum(value[1] for value in formatted),
                     "results": {s["step_id"]: lookup[text] for s, text in zip(chunk, texts, strict=True)}}
            if not is_control:
                saved["sentence_counts"] = sentence_counts
            _check_hits(saved, ids)
            if is_control:
                _check_control(saved, _read(raw_dir / path.name))
            atomic_json(path, saved)
            new_searches += len(chunk)
            processing_seconds += time.perf_counter() - begin
            if start % 640 == 0:
                base.volume.commit()
        if is_control:
            _check_control(saved, _read(raw_dir / path.name))
        else:
            for name in retention:
                retention[name] += saved["sentence_counts"][name]
        checked += len(chunk)
    result = {**common, **rule, "mode": mode, "experiment_id": folder.name, "status": status,
              "volume_results_dir": str(folder).removeprefix("/data"), "searches_total": len(steps),
              "sample_searches": checked if mode == "sample" else None, "searches_checked": checked,
              "new_searches": new_searches, "setup_seconds": setup_seconds,
              "processing_seconds": processing_seconds, "elapsed_seconds": time.perf_counter() - started,
              "estimated_full_processing_minutes": processing_seconds / new_searches * len(steps) / 60 if new_searches else None,
              "retention": {**retention,
                            "kept_fraction": retention["retained_sentences"] / retention["original_sentences"] if retention["original_sentences"] else None,
                            "newly_empty_fraction": retention["newly_empty_steps"] / retention["nonempty_steps"] if retention["nonempty_steps"] else None} if not is_control else None,
              "control_verified": is_control and status == "sample_complete"}
    if mode == "full" and status == "complete":
        summary = evaluate(run, folder, steps)
        baseline = {r["agent"]: r for r in baseline_summary}
        comparison = [{"agent": row["agent"], "metric": metric, "baseline": baseline[row["agent"]][metric],
                       "filtered": row[metric], "delta_percentage_points": 100 * (row[metric] - baseline[row["agent"]][metric])}
                      for row in summary for metric in METRICS]
        with (folder / "comparison_by_agent.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
            writer.writeheader()
            writer.writerows(comparison)
        result.update(summary=summary, baseline_summary=baseline_summary, comparison=comparison)
        atomic_json(folder / "complete.json", result)
    atomic_json(folder / f"{mode}_report.json", result)
    base.volume.commit()
    return result


@app.function(image=image, volumes={"/data": base.volume}, cpu=(0.125, 0.125),
              memory=(512, 1024), timeout=10 * 3600, retries=0, max_containers=1, scaledown_window=2)
def run_both(run_id: str = BASELINE_RUN_ID, seconds: int = 3600):
    if not 120 <= seconds <= 3600:
        raise ValueError("Use 120 to 3600 seconds for each full replay slice")
    inspection = inspect_run.remote(run_id, 100)
    fields = ("run_id", "adapter", "index", "steps", "classifier_id", "worker_sha256")
    identity = {key: inspection[key] for key in fields}
    report = Path(base.ROOT) / "filtering" / run_id / "drivers" / fingerprint({
        "worker_sha256": identity["worker_sha256"], "classifier_id": identity["classifier_id"]}) / "both_report.json"
    state = {**identity, "status": "running", "inspection": inspection, "policies": {},
             "volume_report": str(report).removeprefix("/data")}

    def persist(stage):
        base.volume.reload()
        state["stage"] = stage
        atomic_json(report, state)
        base.volume.commit()
        print(json.dumps({"stage": stage, "status": state["status"], "volume_report": state["volume_report"],
                          "searches_checked": {k: v.get("full", {}).get("searches_checked", 0)
                                               for k, v in state["policies"].items()}}), flush=True)

    def execute(mode, keep, duration, threshold=None):
        result = replay.remote(mode, run_id, keep, duration, threshold)
        if any(result.get(key) != identity[key] for key in fields):
            raise ValueError("A filtering stage changed the inspected model, worker, or baseline artifacts")
        return result

    persist("inspected")
    try:
        state["control"] = execute("sample", 100, 600)
        if state["control"]["status"] != "sample_complete" or not state["control"]["control_verified"]:
            raise RuntimeError("The current 100% control did not complete and match Baseline 4")
        persist("control_complete")
        for keep, threshold in ((50, None), (100, 0.05)):
            key = policy_key(keep, threshold)
            state["policies"][key] = {"sample": execute("sample", keep, 600, threshold)}
            if state["policies"][key]["sample"]["status"] != "sample_complete":
                raise RuntimeError(f"{key} sample did not complete")
            persist(key + "_sample_complete")
            previous = 0
            while True:
                result = execute("full", keep, seconds, threshold)
                state["policies"][key]["full"] = result
                persist(key + "_full")
                if result["status"] == "complete":
                    if result["searches_checked"] != inspection["searches_total"]:
                        raise RuntimeError(f"{key} completion has incomplete search coverage")
                    break
                if result["status"] != "paused_at_time_limit" or result["searches_checked"] <= previous:
                    raise RuntimeError(f"{key} full replay failed or made no progress")
                previous = result["searches_checked"]
        state["status"] = "complete"
        persist("both_complete")
        return state
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error))
        persist("failed")
        raise


def _mirror_both(result, reports):
    import shutil
    atomic_json(reports / "both_report.json", result)
    atomic_json(reports / "inspect_keep_100.json", result["inspection"])
    atomic_json(reports / "sample_keep_100.json", result["control"])
    atomic_json(reports / "keep_100" / "sample_report.json", result["control"])
    for key, stages in result["policies"].items():
        folder = reports / key
        for mode, stage in stages.items():
            atomic_json(reports / f"{mode}_{key}.json", stage)
            atomic_json(folder / f"{mode}_report.json", stage)
        for name in ("summary_by_agent.csv", "question_metrics.csv", "comparison_by_agent.csv", "complete.json"):
            with (folder / name).open("wb") as handle:
                base.volume.read_file_into_fileobj(str(Path(stages["full"]["volume_results_dir"]) / name), handle)
    source = reports / "source"
    source.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, source / "modal_filtering_contrastive.py")
    notebook = HERE.parent / "notebooks" / "IR_Final_Contrastive_Filtering_evaluation.ipynb"
    shutil.copy2(notebook, source / notebook.name)


@app.local_entrypoint()
def main(mode: str = "inspect", run_id: str = BASELINE_RUN_ID, keep_percent: int = 100,
         seconds: int = 600, score_threshold: float | None = None):
    if mode not in {"inspect", "sample", "full", "both"}:
        raise ValueError("mode must be inspect, sample, full, or both")
    if mode == "both":
        if keep_percent != 100 or score_threshold is not None:
            raise ValueError("both runs the fixed 50% and 0.05 policies; omit policy arguments")
        result = run_both.remote(run_id, seconds)
        reports = HERE.parent / "results" / "filtering" / ("worker_" + result["worker_sha256"][:20])
        _mirror_both(result, reports)
        import subprocess
        import sys
        subprocess.run([sys.executable, str(HERE / "verify_contrastive_filtering.py")], check=True)
        print(json.dumps(result, indent=2))
        return
    selection_rule(keep_percent, score_threshold)
    if mode == "inspect" and score_threshold is not None:
        raise ValueError("Inspection checks the shared artifacts; omit score_threshold")
    result = (inspect_run.remote(run_id, keep_percent) if mode == "inspect"
              else replay.remote(mode, run_id, keep_percent, seconds, score_threshold))
    reports = HERE.parent / "results" / "filtering" / ("worker_" + result["worker_sha256"][:20])
    target = reports / f"{mode}_{policy_key(keep_percent, score_threshold)}.json"
    atomic_json(target, result)
    print(json.dumps(result, indent=2))
