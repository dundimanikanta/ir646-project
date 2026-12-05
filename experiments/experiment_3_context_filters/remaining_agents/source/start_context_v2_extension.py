"""Submit Experiment 3's remaining four-agent evaluation in the new account, detached."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--runtime-dir", type=Path, default=project.parent / ".runtime/context_v2_remaining_four50")
    args = parser.parse_args()
    runtime = args.runtime_dir.resolve()
    archive = project / "results/filtering/drop_stop/full_transfer/7bc47b0ee129968afb46/bundle.zip"
    with zipfile.ZipFile(archive) as zipped:
        baseline = json.loads(zipped.read("bcp/baseline_manifest.json"))
    for name, expected in baseline["local_source_sha256"].items():
        if hashlib.sha256((runtime / "code" / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Historical runtime source differs: {name}")
    original = project / "experiments/experiment_3_context_filters"
    for variant in ("bce", "pairwise", "hybrid"):
        config = json.loads((original / variant / "experiment.json").read_text())
        if hashlib.sha256((runtime / "code/modal_filtering_context_v2.py").read_bytes()).hexdigest() != config["worker_sha256"]:
            raise ValueError("The original Experiment 3 evaluation worker is required")
        for name, expected in config["checkpoint_files_sha256"].items():
            if hashlib.sha256((runtime / "model/sentence_filter_context_v2" / variant / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Experiment 3 checkpoint differs: {variant}/{name}")
    for name in ("modal_context_v2_extension.py", "merge_context_v2_extension.py"):
        shutil.copy2(project / "code" / name, runtime / "code" / name)
    helper = Path("filtering/context_v2_control_alignment.py")
    (runtime / "code" / helper).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(project / "code" / helper, runtime / "code" / helper)
    historical = runtime / "experiments/experiment_3_context_filters"
    historical.parent.mkdir(parents=True, exist_ok=True)
    if not historical.exists():
        historical.symlink_to(original, target_is_directory=True)
    # Load the historical six-file baseline before importing any Modal worker.
    sys.path.insert(0, str(runtime / "code"))
    if any(key.startswith(("MODAL_TOKEN_", "MODAL_OAUTH_")) for key in os.environ):
        raise ValueError("Remove authentication environment overrides before selecting the explicit profile")
    os.environ["MODAL_PROFILE"] = args.profile
    import modal
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != args.workspace or workspace.name != "manikantaganeni":
        raise ValueError("Use the explicitly authorized new workspace")
    import modal_context_v2_extension as extension
    with modal.enable_output(), extension.app.run(detach=True):
        call = extension.extension_pipeline.spawn(workspace.name)
        receipt = {"status": "submitted", "app_id": extension.app.app_id,
                   "function_call_id": call.object_id, "profile": args.profile, "workspace": workspace.name,
                   "detached": True, "experiment": 3, "variants": ["bce", "pairwise", "hybrid"],
                   "keep_percent": 50, "selected_agents": ["qwen35-35b-a3b", "ds4pro", "kimi26", "glm51"],
                   "questions_per_agent": 830, "searches_per_filter": 80861,
                   "preserved_original_agents": ["tongyi-dr", "gpt-oss-120b-high"],
                   "runtime_directory": str(runtime), "volume": "ir646-agentir"}
        path = original / "remaining_agents/launch.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({**receipt, "local_receipt": str(path)}), flush=True)


if __name__ == "__main__":
    main()
