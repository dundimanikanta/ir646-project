"""Upload prepared inputs and launch in an explicitly selected Modal workspace."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agentir_config import atomic_json, fingerprint
from prepare_context_transfer import verify_bundle


def validate_destination(expected_workspace, destination_workspace):
    if not expected_workspace or destination_workspace != expected_workspace:
        raise ValueError("Authenticated workspace differs from the explicitly selected destination")


def configure_profile(profile, environment):
    if not profile:
        raise ValueError("Supply an explicit Modal profile")
    if any(name.startswith(("MODAL_TOKEN_", "MODAL_OAUTH_")) for name in environment):
        raise ValueError("Remove Modal authentication environment overrides before selecting a profile")
    environment["MODAL_PROFILE"] = profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="Profile authenticated to the selected Modal workspace")
    parser.add_argument("--workspace", required=True, help="Expected destination workspace name")
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent.parent /
                        "results/filtering/drop_stop/context_transfer")
    args = parser.parse_args()
    manifest = verify_bundle(args.bundle)
    configure_profile(args.profile, os.environ)
    # Modal reads MODAL_PROFILE during import, so these imports must stay here.
    import modal

    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    validate_destination(args.workspace, workspace.name)
    import modal_context_drop_stop as worker

    bundle_id = fingerprint(manifest)
    remote = worker.ROOT / "inputs" / bundle_id
    destination = modal.Volume.from_name(worker.VOLUME_NAME, create_if_missing=True)
    with destination.batch_upload(force=True) as upload:
        for name in sorted(manifest["files"]):
            upload.put_file(args.bundle / name, str(remote / name).removeprefix("/data"))
        upload.put_file(args.bundle / "bundle_manifest.json",
                        str(remote / "bundle_manifest.json").removeprefix("/data"))
    print(json.dumps({"status": "inputs_uploaded", "profile": args.profile, "workspace": workspace.name,
                      "bundle_id": bundle_id, "bytes": manifest["total_bytes"]}), flush=True)
    with modal.enable_output(), worker.app.run(detach=True):
        call = worker.pipeline.spawn(bundle_id, workspace.name)
        result = {"status": "submitted", "app_id": worker.app.app_id,
                  "function_call_id": call.object_id, "profile": args.profile,
                  "workspace": workspace.name, "bundle_id": bundle_id,
                  "volume": worker.VOLUME_NAME, "detached": True}
        receipt = Path(__file__).resolve().parent.parent / "results" / "filtering" / "drop_stop" / (
            worker.app.app_id + "_context_run.json")
        atomic_json(receipt, result)
        print(json.dumps({**result, "local_receipt": str(receipt)}, indent=2))


if __name__ == "__main__":
    main()
