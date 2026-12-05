"""Assemble selected-agent controls from strictly checked original model batches."""
from __future__ import annotations


def align_control_batches(selected_steps, sample_starts, original_batches,
                          score_original_batch, check_original_batch, batch_size=64):
    """Recompute complete original batches before assembling selected controls.

    The scoring callback receives the original global batch start and its complete,
    ordered steps. Its result contains ``step_ids``, ``results``, and a boolean
    ``clipped_by_step`` mapping. The checking callback must strictly compare that
    fresh batch with its saved baseline. Any failure aborts before controls return.
    No saved baseline results are copied by this function.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not selected_steps:
        raise ValueError("Selected control steps must be nonempty")
    starts = list(sample_starts)
    if (not starts or len(starts) != len(set(starts))
            or any(type(start) is not int or start < 0 or start >= len(selected_steps)
                   or start % batch_size for start in starts)):
        raise ValueError("Sample starts must be unique aligned selected-batch positions")
    chunks = {start: selected_steps[start:start + batch_size] for start in starts}
    needed = set()
    for chunk in chunks.values():
        for step in chunk:
            original_start = step.get("_raw_batch_start")
            if type(original_start) is not int or original_start < 0 or original_start % batch_size:
                raise ValueError("Selected step needs its original aligned global batch")
            needed.add(original_start)
    expected = {}
    for original_start in sorted(needed):
        original = original_batches.get(original_start)
        if not original or len(original) > batch_size:
            raise ValueError("Missing or invalid complete original batch")
        ids = [step["step_id"] for step in original]
        if len(ids) != len(set(ids)):
            raise ValueError("Original batch contains duplicate search steps")
        expected[original_start] = ids
    for chunk in chunks.values():
        for step in chunk:
            if step["step_id"] not in expected[step["_raw_batch_start"]]:
                raise ValueError("Selected search step is missing from its original batch")

    verified = {}
    for original_start in sorted(needed):
        fresh = score_original_batch(original_start, original_batches[original_start])
        ids = expected[original_start]
        if (fresh.get("step_ids") != ids or set(fresh.get("results", {})) != set(ids)
                or set(fresh.get("clipped_by_step", {})) != set(ids)
                or any(type(value) is not bool for value in fresh["clipped_by_step"].values())):
            raise ValueError("Fresh original-batch results do not cover its exact ordered steps")
        check_original_batch(original_start, fresh)
        verified[original_start] = fresh

    controls = {}
    for start, chunk in chunks.items():
        controls[start] = {
            "step_ids": [step["step_id"] for step in chunk],
            "results": {step["step_id"]: verified[step["_raw_batch_start"]]["results"][step["step_id"]]
                        for step in chunk},
            "clipped_reasonings": sum(verified[step["_raw_batch_start"]]["clipped_by_step"][step["step_id"]]
                                      for step in chunk),
        }
    return controls
