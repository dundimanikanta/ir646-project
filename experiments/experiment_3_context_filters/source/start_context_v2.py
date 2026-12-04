"""Submit the context-filter pipeline and exit without waiting for its results."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

import modal

import modal_filtering_context_v2 as worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", required=True, help="Comma-separated saved agent IDs")
    parser.add_argument("--keep-percent", required=True, type=int, choices=(25, 50, 75))
    parser.add_argument("--variant", default="all", choices=(*worker.VARIANTS, "all"))
    parser.add_argument("--run-id", default=worker.BASELINE_RUN_ID)
    parser.add_argument("--seconds", type=int, default=3600)
    args = parser.parse_args()
    chosen = worker.selected_agents(args.agents)
    if not 120 <= args.seconds <= 3600:
        parser.error("--seconds must be between 120 and 3600")
    with modal.enable_output(), worker.app.run(detach=True):
        call = worker.run_pipeline.spawn(args.run_id, args.variant, args.keep_percent,
                                         args.seconds, ",".join(chosen))
        receipt = {"status": "submitted", "app_id": worker.app.app_id,
                   "function_call_id": call.object_id, "selected_agents": chosen,
                   "variant": args.variant, "keep_percent": args.keep_percent,
                   "run_id": args.run_id, "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
                   "worker_sha256": hashlib.sha256((worker.HERE / "modal_filtering_context_v2.py").read_bytes()).hexdigest()}
        target = worker.HERE.parent / "results" / "filtering" / "context_v2" / "launches" / (call.object_id + ".json")
        worker.atomic_json(target, receipt)
        print(json.dumps({**receipt, "local_receipt": str(target)}, indent=2))


if __name__ == "__main__":
    main()
