"""Download only reusable context-ablation inputs from an existing Modal volume."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

from agentir_config import MODEL_ID, QUERY_PREFIX, REVISIONS, fingerprint

BASELINE_RUN_ID = "10200950ca96b1ec4d6b"
LARGER_RUN_ID = "1eb5461299e308a3e6d7"
POOL_CHECK_ID = "606e379874c59841ce74"
ADAPTER_SHA256 = "03e992bc5361f075b0279ec2466e2e7bff6fee052b28d3e8e1736ac537e4f733"
FORMAT = "ir646_context_transfer_v1"


def _safe_path(root, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or not name.parts or ".." in name.parts or "\\" in relative:
        raise ValueError("Bundle paths must be relative POSIX paths without traversal")
    path = Path(root) / name
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("Bundle path resolves outside its root")
    return path


def _digest(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def _read_local(path):
    with Path(path).open("rb") as handle:
        yield from iter(lambda: handle.read(1024 * 1024), b"")


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_bundle(root):
    root = Path(root)
    manifest = json.loads((root / "bundle_manifest.json").read_text())
    if manifest["format"] != FORMAT or not manifest["files"]:
        raise ValueError("Unsupported or empty transfer bundle")
    if sum(item["bytes"] for item in manifest["files"].values()) != manifest["total_bytes"]:
        raise ValueError("Bundle byte count does not match its file manifest")
    for name, expected in manifest["files"].items():
        if _digest(_safe_path(root, name)) != expected:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    return manifest


def export_bundle(read_file, destination, source_profile, source_workspace,
                  source_volume="ir646-agentir", adapter_directory=None):
    """read_file(volume_path) yields bytes; this function never starts Modal compute.

    Completed files are checksum-verified and reused after interruption. A partial
    current file is downloaded again because Volume.read_file has no range argument.
    Public Qwen/MiniLM weights are deliberately excluded.
    """
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "bundle_manifest.json").exists():
        manifest = verify_bundle(root)
        if (manifest["baseline_run_id"], manifest["larger_run_id"], manifest["pool_check_id"]) != (
                BASELINE_RUN_ID, LARGER_RUN_ID, POOL_CHECK_ID):
            raise ValueError("Existing bundle belongs to different source runs")
        return manifest
    baseline = f"agentir/experiments/{BASELINE_RUN_ID}"
    larger = f"agentir/drop_stop/larger_runs/{LARGER_RUN_ID}"
    pool = f"agentir/drop_stop/teacher_usefulness/{POOL_CHECK_ID}"
    read_json = lambda path: json.loads(b"".join(read_file(path)))
    original = read_json(baseline + "/manifest.json")
    large_manifest = read_json(larger + "/manifest.json")
    marker = read_json(baseline + "/training/training_complete.json")
    if fingerprint(original) != BASELINE_RUN_ID or fingerprint(large_manifest) != LARGER_RUN_ID:
        raise ValueError("Source manifests do not identify the completed runs")
    adapter = PurePosixPath(marker["adapter_path"])
    if adapter.is_absolute():
        try:
            adapter = adapter.relative_to("/data")
        except ValueError as error:
            raise ValueError("Adapter path is outside the source volume") from error
    if ".." in adapter.parts or not adapter.is_relative_to(baseline):
        raise ValueError("Completed adapter is outside its baseline run")
    if (original["model"] != MODEL_ID or original["revisions"][MODEL_ID] != REVISIONS[MODEL_ID]
            or large_manifest["teacher_adapter_sha256"] != ADAPTER_SHA256):
        raise ValueError("Source teacher model or adapter differs from the completed experiment")
    tasks = {
        "data/train_states.jsonl": larger + "/train_states.jsonl",
        "data/dev_states.jsonl": larger + "/dev_states.jsonl",
        "data/split_audit.json": larger + "/data_audit.json",
        "pool/key_to_index.json": pool + "/key_to_index.json",
        "pool/dev_rows.jsonl": pool + "/dev_rows.jsonl",
        "pool/reference_predictions.jsonl": pool + "/predictions.jsonl",
        "pool/manifest.json": pool + "/manifest.json",
        "pool/model_input_audit.json": pool + "/model_input_audit.json",
        "retriever/adapter/adapter_model.safetensors": str(adapter / "adapter_model.safetensors"),
        "retriever/adapter/adapter_config.json": str(adapter / "adapter_config.json"),
    }
    tasks.update({f"pool/vectors/{start:06d}.npy": pool + f"/vectors/{start:06d}.npy"
                  for start in range(0, 4096, 128)})
    progress_path = root / ".transfer_progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    files = {}
    for name, source in tasks.items():
        path = _safe_path(root, name)
        previous = progress.get(name)
        cached = bool(previous and previous["source"] == source and path.is_file()
                      and _digest(path) == previous["file"])
        if not cached:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".part")
            local = (Path(adapter_directory) / "adapter_model.safetensors" if adapter_directory
                     and name == "retriever/adapter/adapter_model.safetensors" else None)
            if local is not None and local.is_file():
                chunks = _read_local(local)
            else:
                chunks = read_file(source)
            with temporary.open("wb") as handle:
                for block in chunks:
                    handle.write(block)
            temporary.replace(path)
            progress[name] = {"source": source, "file": _digest(path)}
            _json(progress_path, progress)
        files[name] = progress[name]["file"]
        print(json.dumps({"file": name, "bytes": files[name]["bytes"], "cached": cached}), flush=True)
    if files["retriever/adapter/adapter_model.safetensors"]["sha256"] != ADAPTER_SHA256:
        raise ValueError("Transferred adapter checksum differs from Baseline 4")
    pool_manifest = json.loads((root / "pool/manifest.json").read_text())
    if fingerprint(pool_manifest) != POOL_CHECK_ID:
        raise ValueError("Transferred document pool manifest changed")
    metadata = {"model_id": original["model"], "model_revision": original["revisions"][MODEL_ID],
                "config": original["config"], "query_prefix": QUERY_PREFIX,
                "baseline_run_id": BASELINE_RUN_ID, "adapter_sha256": ADAPTER_SHA256,
                "source_sha256": original["local_source_sha256"],
                "student_model": large_manifest["student_model"],
                "student_revision": large_manifest["student_revision"],
                "larger_run_id": LARGER_RUN_ID, "pool_check_id": POOL_CHECK_ID}
    name = "retriever/metadata.json"
    _json(_safe_path(root, name), metadata)
    files[name] = _digest(root / name)
    manifest = {"format": FORMAT, "source_profile": source_profile,
                "source_workspace": source_workspace, "source_volume": source_volume,
                "baseline_run_id": BASELINE_RUN_ID, "larger_run_id": LARGER_RUN_ID,
                "pool_check_id": POOL_CHECK_ID, "files": files,
                "total_bytes": sum(item["bytes"] for item in files.values())}
    _json(root / "bundle_manifest.json", manifest)
    verify_bundle(root)
    progress_path.unlink(missing_ok=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-profile", required=True)
    parser.add_argument("--source-workspace", required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent /
                        "results/filtering/drop_stop/context_transfer")
    parser.add_argument("--adapter-dir", type=Path)
    args = parser.parse_args()
    if any(key.startswith(("MODAL_TOKEN_", "MODAL_OAUTH_")) for key in os.environ):
        raise RuntimeError("Remove Modal authentication environment overrides before selecting a source profile")
    os.environ["MODAL_PROFILE"] = args.source_profile
    import modal

    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != args.source_workspace:
        raise RuntimeError("Selected profile does not identify the requested source workspace")
    volume = modal.Volume.from_name("ir646-agentir", create_if_missing=False)
    manifest = export_bundle(volume.read_file, args.output, args.source_profile, args.source_workspace,
                             adapter_directory=args.adapter_dir)
    print(json.dumps({"status": "ready", "bundle": str(args.output.resolve()),
                      "files": len(manifest["files"]), "bytes": manifest["total_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
