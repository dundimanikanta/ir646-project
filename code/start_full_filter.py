"""Upload a complete verified input archive and launch training plus evaluation detached."""
from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

from agentir_config import atomic_json, fingerprint
from start_context_drop_stop import configure_profile, validate_destination


def verify_archive(path):
    import hashlib
    from pathlib import PurePosixPath

    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("full_manifest.json"))
        if manifest["format"] != "ir646_full_filter_transfer_v1":
            raise ValueError("A complete experiment transfer archive is required")
        if (manifest["train_groups"], manifest["dev_groups"], manifest["searches"],
                manifest["corpus_documents"]) != (4753, 485, 127600, 100195):
            raise ValueError("Partial input archives cannot launch the full experiment")
        for name, expected in manifest["files"].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError("Invalid archive member path")
            digest, size = hashlib.sha256(), 0
            with archive.open(name) as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
            if {"bytes": size, "sha256": digest.hexdigest()} != expected:
                raise ValueError(f"Archive input checksum differs: {name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    manifest = verify_archive(args.archive)
    bundle_id = fingerprint(manifest)
    configure_profile(args.profile, os.environ)
    import modal
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    validate_destination(args.workspace, workspace.name)
    import modal_full_lookahead_filter as worker
    if workspace.name != worker.WORKSPACE:
        raise ValueError("Launch the full experiment in the explicitly authorized new workspace")
    destination = modal.Volume.from_name(worker.VOLUME_NAME, create_if_missing=True)
    with destination.batch_upload(force=True) as upload:
        upload.put_file(args.archive, "/context_drop_stop/full_imports/" + bundle_id + ".zip")
    print(json.dumps({"status": "full_inputs_uploaded", "bundle_id": bundle_id,
                      "workspace": workspace.name, "bytes": args.archive.stat().st_size}), flush=True)
    with modal.enable_output(), worker.app.run(detach=True):
        call = worker.pipeline.spawn(bundle_id, workspace.name)
        receipt = {"status": "submitted", "app_id": worker.app.app_id,
                   "function_call_id": call.object_id, "profile": args.profile,
                   "workspace": workspace.name, "bundle_id": bundle_id, "detached": True,
                   "train_groups": 4753, "dev_groups": 485, "agents": 6,
                   "questions_per_agent": 830, "searches": 127600,
                   "corpus_documents": 100195, "volume": worker.VOLUME_NAME}
        path = Path(__file__).resolve().parent.parent / "results/filtering/drop_stop/full_run_launch.json"
        atomic_json(path, receipt)
        print(json.dumps({**receipt, "local_receipt": str(path)}), flush=True)


if __name__ == "__main__":
    main()
