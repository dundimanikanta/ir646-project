"""Bounded joint-deletion targets scored by known-positive rank and margin."""
from __future__ import annotations

import math
import operator

from filtering.drop_stop_teacher import rebuild, split_reasoning
from filtering.teacher_usefulness import rank_positive


def enumerate_actions(original_indices, max_pairs=128):
    """Singles, structurally ordered pairs, then STOP; no retrieval labels needed.

    Pairs are ordered by distance between current positions, then by position.
    Thus adjacent remaining sentences are considered first, including after drops.
    """
    indices = list(original_indices)
    if (type(max_pairs) is not int or max_pairs < 0
            or any(type(i) is not int or i < 0 for i in indices)
            or indices != sorted(set(indices))):
        raise ValueError("Supply sorted unique nonnegative indices and a nonnegative pair cap")
    actions = [[i] for i in indices]
    count = 0
    for distance in range(1, len(indices)):
        for start in range(len(indices) - distance):
            if count == max_pairs:
                return actions + [[]]
            actions.append([indices[start], indices[start + distance]])
            count += 1
    return actions + [[]]


def _objective(scores, positive_index):
    values = [float(score) for score in scores]
    if len(values) < 2 or not all(math.isfinite(value) for value in values):
        raise ValueError("Supply finite scores for the known positive and competing documents")
    rank = rank_positive(values, positive_index)
    margin = values[positive_index] - max(value for i, value in enumerate(values) if i != positive_index)
    return rank, -margin


def generate_trajectory(row, score_reasonings, positive_index, mode="greedy", max_pairs=128,
                        on_state=None, max_candidates=4096):
    """Follow strictly improving single or joint deletions; exact ties STOP.

    ``score_reasonings(texts)`` returns the same document-score columns per text.
    The minimized objective is ``(positive_rank, -positive_margin)``. Each pair
    is one joint action, never a sequence with an unverified intermediate drop.
    An entire state's action set must fit the unique-text scoring budget. If it
    does not, a STOP-only state marked ``budget_exhausted`` is emitted; it must
    be excluded from student training because its action set is incomplete.
    """
    if mode not in ("greedy", "lookahead"):
        raise ValueError("Choose greedy or lookahead teacher search")
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("The candidate budget must include at least the original reasoning")
    if type(max_pairs) is not int or max_pairs < 0:
        raise ValueError("The pair cap must be a nonnegative integer")
    if isinstance(positive_index, bool):
        raise ValueError("The known-positive index must be an integer")
    try:
        positive_index = operator.index(positive_index)
    except TypeError as error:
        raise ValueError("The known-positive index must be an integer") from error
    reasoning = row["reasoning"]
    spans = split_reasoning(reasoning)
    original = rebuild(reasoning, spans, range(len(spans)))
    if original != reasoning.strip():
        raise ValueError(f"Sentence reconstruction failed for {row['query_id']}")
    remaining = list(range(len(spans)))
    states, actions, cache = [], [], {}
    cache_hits = 0
    document_count = None

    def score_missing(texts):
        nonlocal cache_hits, document_count
        missing = list(dict.fromkeys(text for text in texts if text not in cache))
        cache_hits += len(texts) - len(missing)
        if not missing:
            return
        scores = score_reasonings(missing)
        if len(scores) != len(missing):
            raise ValueError("Qwen score count does not match deletion candidates")
        scored = []
        for values in scores:
            if document_count is None:
                document_count = len(values)
            if len(values) != document_count:
                raise ValueError("Document-score columns changed within a retrieval group")
            scored.append(_objective(values, positive_index))
        cache.update(zip(missing, scored, strict=True))

    score_missing([original])
    initial = cache[original]
    while True:
        current = rebuild(reasoning, spans, remaining)
        candidates = enumerate_actions(remaining, max_pairs if mode == "lookahead" else 0)
        texts = [rebuild(reasoning, spans, [i for i in remaining if i not in drop])
                 for drop in candidates]
        missing = set(text for text in texts if text not in cache)
        exhausted = len(cache) + len(missing) > max_candidates
        omitted = len(candidates) - 1 if exhausted else 0
        if exhausted:
            candidates, texts = [[]], [current]
        score_missing(texts)
        objectives = [cache[text] for text in texts]
        stop_index = len(candidates) - 1
        best = min(range(len(candidates)), key=objectives.__getitem__)
        selected = best if objectives[best] < objectives[-1] else stop_index
        state = {"query_id": row["query_id"], "question_id": row["question_id"],
                 "query": row["query"], "reasoning": current,
                 "sentences": [reasoning[spans[i][0]:spans[i][1]] for i in remaining],
                 "original_indices": list(remaining), "candidate_actions": candidates,
                 "candidate_objectives": [list(value) for value in objectives],
                 "candidate_ranks": [value[0] for value in objectives],
                 "candidate_margins": [-value[1] for value in objectives],
                 "teacher_current_objective": list(objectives[-1]),
                 "target_action": selected, "budget_exhausted": exhausted,
                 "omitted_actions": omitted}
        states.append(state)
        if on_state:
            on_state(state)
        if selected == stop_index:
            actions.append({"stop": True})
            return {"states": states, "actions": actions,
                    "retained_indices": list(remaining), "final_reasoning": current,
                    "initial_objective": list(initial), "final_objective": list(cache[current]),
                    "initial_rank": initial[0], "final_rank": cache[current][0],
                    "initial_margin": -initial[1], "final_margin": -cache[current][1],
                    "initial_sentences": len(spans), "retained_sentences": len(remaining),
                    "candidate_queries": len(cache), "cache_hits": cache_hits,
                    "mode": mode, "max_pairs": max_pairs if mode == "lookahead" else 0,
                    "max_candidates": max_candidates,
                    "stop_reason": "candidate_budget" if exhausted else "no_improvement"}
        dropped = candidates[selected]
        actions.append({"drop_indices": list(dropped)})
        remaining = [i for i in remaining if i not in dropped]
