"""Prepare pinned data and import the published Qwen adapter; no GPU or training."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import modal

import modal_agentir as base
from agentir_config import atomic_json, validate_run

HERE = Path(__file__).resolve().parent
RUN_ID = "10200950ca96b1ec4d6b"
ADAPTER_SHA256 = "03e992bc5361f075b0279ec2466e2e7bff6fee052b28d3e8e1736ac537e4f733"
PUBLISHED = Path("/root/published_adapter")
SETTINGS = Path("/root/published_experiment_config.json")
FILES = ("adapter_model.safetensors", "adapter_config.json")
app = modal.App("ir646-import-published-adapter")
image = (base.image
         .add_local_file(str(HERE / "import_published_adapter.py"), "/root/import_published_adapter.py")
         .add_local_file(str(HERE.parent / "experiment_config.json"), str(SETTINGS))
         .add_local_dir(str(HERE.parent / "model" / "final_adapter"), str(PUBLISHED)))


def _check_target(run, published):
    training = run / "training"
    marker = training / "training_complete.json"
    metadata = json.loads(marker.read_text()) if marker.exists() else None
    target = Path(metadata["adapter_path"]) if metadata is not None else training / "final_adapter"
    if metadata is not None and metadata.get("adapter_sha256", ADAPTER_SHA256) != ADAPTER_SHA256:
        raise ValueError("Existing adapter metadata identifies a different checkpoint")
    for name in FILES:
        path = target / name
        if path.exists() and path.read_bytes() != (published / name).read_bytes():
            raise ValueError(f"Conflicting existing adapter file: {path}")
        if metadata is not None and not path.is_file():
            raise ValueError(f"Completed adapter file is missing: {path}")
    if metadata is None and training.exists() and any(p.name != "final_adapter" for p in training.iterdir()):
        raise ValueError("Existing training state found; use a clean Modal workspace")
    return metadata is not None


@app.function(image=image, volumes={"/data": base.volume}, cpu=(base.CPU_CORES, base.CPU_CORES),
              memory=(base.MEMORY_MIB, base.MEMORY_MIB), timeout=1800, retries=0, max_containers=1,
              scaledown_window=2)
def import_published_adapter():
    from agentir_data import prepare

    base.volume.reload()
    if hashlib.sha256((PUBLISHED / FILES[0]).read_bytes()).hexdigest() != ADAPTER_SHA256:
        raise ValueError("Published adapter SHA256 does not match the released checkpoint")
    json.loads((PUBLISHED / FILES[1]).read_text())
    revisions = json.loads(SETTINGS.read_text())["revisions"]
    root = Path(base.ROOT)
    pins = root / "sources" / "modal_source_pins.json"
    if pins.exists() and json.loads(pins.read_text()) != revisions:
        raise ValueError("Existing source pins differ; use a clean Modal workspace")
    run = root / "experiments" / RUN_ID
    if (run / "manifest.json").exists():
        validate_run(run)
    already_available = _check_target(run, PUBLISHED)
    if not pins.exists():
        atomic_json(pins, revisions)
        base.volume.commit()
    prepared = prepare(root, base.volume.commit, precision="bf16")
    if prepared["run_id"] != RUN_ID:
        raise ValueError("Prepared sources/configuration differ from the published baseline")
    if not already_available:
        target = run / "training" / "final_adapter"
        target.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            shutil.copy2(PUBLISHED / name, target / name)
        atomic_json(run / "training" / "training_complete.json", {
            "status": "imported_published_checkpoint", "training_performed": False,
            "adapter_path": str(target), "adapter_sha256": ADAPTER_SHA256,
            "source": "repository model/final_adapter",
            "note": "Compatibility marker for evaluation; no training was performed by this import.",
        })
        base.volume.commit()
    return {"status": "ready", "run_id": RUN_ID, "adapter_sha256": ADAPTER_SHA256,
            "already_available": already_available, "training_performed": False,
            "next": "Run the existing benchmark, encode, and replay stages sequentially."}


@app.local_entrypoint()
def main():
    print(json.dumps(import_published_adapter.remote(), indent=2))
