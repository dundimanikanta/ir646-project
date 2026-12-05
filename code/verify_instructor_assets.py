"""Check supplied checkpoint bytes before an instructor launches a GPU rerun."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classifier", choices=("all", "bce", "contrastive", "context", "drop-stop"),
                        default="all")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "docs/instructor_artifacts.json").read_text())
    families = {"bce": ("bce",), "contrastive": ("contrastive",),
                "context": ("context_bce", "context_pairwise", "context_hybrid"),
                "drop-stop": ("drop_stop",)}
    names = tuple(manifest["model_artifacts"]) if args.classifier == "all" else (
        "qwen_adapter", *families[args.classifier])
    problems = []
    for name in names:
        group = manifest["model_artifacts"][name]
        digests = {}
        for filename, expected in group["files"].items():
            path = ROOT / group["directory"] / filename
            if not path.is_file():
                problems.append("Missing: " + str(path.relative_to(ROOT)))
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected["sha256"] or path.stat().st_size != expected["bytes"]:
                problems.append("Different checkpoint bytes: " + str(path.relative_to(ROOT)))
            digests[filename] = actual
        if "bundle_id" in group and len(digests) == len(group["files"]):
            actual = hashlib.sha256(json.dumps(
                digests, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
            if actual != group["bundle_id"]:
                problems.append("Classifier bundle differs: " + name)
    if problems:
        raise SystemExit("\n".join(problems) + "\nObtain the original checkpoint files described in docs/ARTIFACTS.md.")
    print("PASS: supplied checkpoint bytes match the published artifact manifest.")


if __name__ == "__main__":
    main()
