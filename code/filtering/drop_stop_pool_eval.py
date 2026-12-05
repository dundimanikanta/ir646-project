"""Compare a trained DROP/STOP student with fixed-pool reasoning controls."""
from __future__ import annotations

from collections import defaultdict

from filtering.drop_stop_teacher import rebuild, split_reasoning
from filtering.teacher_usefulness import identity, rank_positive

VARIANTS = ("unfiltered", "teacher", "student", "query_only")
CONTROLS = ("unfiltered", "teacher", "query_only")
METRICS = ("rank", "mrr", "recall_1", "recall_5", "recall_10")


def _indexed(rows):
    result = {row["query_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Query IDs must be unique")
    return result


def _indices(indices, count):
    if (not isinstance(indices, list) or indices != sorted(set(indices))
            or any(type(index) is not int or not 0 <= index < count for index in indices)):
        raise ValueError("Retained indices must be ordered unique original sentence indices")


def evaluate_student(rows, select, score, tokenize, key_to_index, reference_records):
    """Callbacks select(query, sentences), score(row, reasonings), tokenize(text).

    References identify the same queries and model-input positive indices. Fresh
    control ranks may differ numerically; those differences are reported, not hidden.
    """
    if not rows or not key_to_index:
        raise ValueError("Supply evaluation rows and a nonempty document mapping")
    indexed, reference = _indexed(rows), _indexed(reference_records)
    if indexed.keys() != reference.keys():
        raise ValueError("Evaluation and reference query IDs must match exactly")
    positions = set(key_to_index.values())
    if (any(type(index) is not int or index < 0 for index in positions)
            or positions != set(range(max(positions) + 1))):
        raise ValueError("Document mapping must identify contiguous model-input indices")
    pool_size = len(positions)
    records, mismatches = [], {name: 0 for name in CONTROLS}
    for row in rows:
        positive = key_to_index[identity(row["documents"][0])]
        saved = reference[row["query_id"]]
        if saved["question_id"] != row["question_id"] or saved["positive_model_index"] != positive:
            raise ValueError("Reference question or positive model-input index changed")
        spans = split_reasoning(row["reasoning"])
        sentences = [row["reasoning"][start:end] for start, end in spans]
        selected = select(row["query"], sentences)
        keep, actions = selected["retained_indices"], selected["actions"]
        _indices(keep, len(spans))
        _indices(row["teacher_retained_indices"], len(spans))
        if not actions or actions[-1]["action"] != "STOP":
            raise ValueError("Student selection must end with STOP")
        if rebuild(row["reasoning"], spans, row["teacher_retained_indices"]) != row["teacher_reasoning"]:
            raise ValueError("Saved teacher reasoning does not match its retained sentence indices")
        student_reasoning = rebuild(row["reasoning"], spans, keep)
        texts = [row["reasoning"], row["teacher_reasoning"], student_reasoning, ""]
        values = score(row, texts)
        if len(values) != len(VARIANTS) or any(len(vector) != pool_size for vector in values):
            raise ValueError("Expected four score vectors matching the fixed document pool")
        record = {"query_id": row["query_id"], "question_id": row["question_id"],
                  "positive_model_index": positive, "original_sentences": len(spans),
                  "teacher_sentences": len(row["teacher_retained_indices"]), "student_sentences": len(keep),
                  "original_reasoning_tokens": len(tokenize(row["reasoning"])),
                  "teacher_reasoning_tokens": len(tokenize(row["teacher_reasoning"])),
                  "student_reasoning_tokens": len(tokenize(student_reasoning)),
                  "student_reasoning": student_reasoning, "student_retained_indices": keep,
                  "student_actions": actions}
        for name, vector in zip(VARIANTS, values, strict=True):
            rank = rank_positive(vector, positive)
            record[name] = {"rank": rank, "mrr": 1 / rank, "recall_1": int(rank <= 1),
                            "recall_5": int(rank <= 5), "recall_10": int(rank <= 10)}
            if name in mismatches:
                mismatches[name] += rank != saved[name]["rank"]
        records.append(record)

    by_question = defaultdict(list)
    for row in records:
        by_question[row["question_id"]].append(row)
    average = lambda group, variant, metric: sum(row[variant][metric] for row in group) / len(group)
    retrieval = {variant: {metric: average(records, variant, metric) for metric in METRICS}
                 for variant in VARIANTS}
    question = {variant: {metric: sum(average(group, variant, metric) for group in by_question.values())
                         / len(by_question) for metric in METRICS} for variant in VARIANTS}

    def paired(first, second):
        return {"improved": sum(row[first]["rank"] < row[second]["rank"] for row in records),
                "tied": sum(row[first]["rank"] == row[second]["rank"] for row in records),
                "worsened": sum(row[first]["rank"] > row[second]["rank"] for row in records)}

    total_tokens = sum(row["original_reasoning_tokens"] for row in records)
    total_sentences = sum(row["original_sentences"] for row in records)
    summary = {"dev_groups": len(records), "dev_questions": len(by_question), "model_documents": pool_size,
               "retrieval_averages": retrieval, "question_averages": question,
               "paired_rank_changes": {name: paired(name, "unfiltered")
                                       for name in ("teacher", "student", "query_only")},
               "student_vs_teacher": paired("student", "teacher"),
               "retained_reasoning_token_fraction": {
                   name: sum(row[name + "_reasoning_tokens"] for row in records) / total_tokens
                         if total_tokens else None for name in ("teacher", "student")},
               "retained_sentence_fraction": {
                   name: sum(row[name + "_sentences"] for row in records) / total_sentences
                         if total_sentences else None for name in ("teacher", "student")},
               "student_stopped_immediately_groups": sum(row["student_actions"][0]["action"] == "STOP"
                                                        for row in records),
               "reference_control_rank_mismatches": mismatches,
               "note": "Known-positive ranks in the unchanged sampled pool; other documents unjudged."}
    return records, summary
