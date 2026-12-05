"""DR-Synth preparation and sequential Qwen-utility DROP/STOP targets."""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import pysbd

if pysbd.__version__ != "0.3.4":
    raise ValueError("Install pysbd==0.3.4 to preserve the existing sentence splitter")

_SEGMENTER = pysbd.Segmenter(language="en", clean=False)
_WORD = re.compile(r"\S+")
MIN_WORDS, MAX_WORDS = 4, 80


def _n_words(text):
    return len(text.split())


def _segment_line(text, offset):
    spans, cursor = [], 0
    for seg in _SEGMENTER.segment(text):
        seg = seg.strip()
        if not seg:
            continue
        start = text.find(seg, cursor)
        if start < 0:
            start = cursor
            seg = text[cursor:].strip()
            if not seg:
                break
            start = text.find(seg, cursor)
        end = start + len(seg)
        spans.append([offset + start, offset + end])
        cursor = end
    return spans


def _merge_short(spans, text):
    merged = []
    for span in spans:
        if merged and _n_words(text[merged[-1][0]:merged[-1][1]]) < MIN_WORDS:
            merged[-1][1] = span[1]
        else:
            merged.append(list(span))
    if len(merged) > 1 and _n_words(text[merged[-1][0]:merged[-1][1]]) < MIN_WORDS:
        last = merged.pop()
        merged[-1][1] = last[1]
    return merged


def _cut_long(span, text):
    words = [(m.start(), m.end()) for m in _WORD.finditer(text, span[0], span[1])]
    if len(words) <= MAX_WORDS:
        return [span]
    n_chunks = -(-len(words) // MAX_WORDS)
    size = -(-len(words) // n_chunks)
    return [[words[i][0], words[min(i + size, len(words)) - 1][1]]
            for i in range(0, len(words), size)]


def split_reasoning(reasoning):
    """The existing character-span splitter, without importing a Modal worker."""
    spans = []
    for match in re.finditer(r"[^\n]+", reasoning):
        line = match.group()
        if not line.strip():
            continue
        for span in _merge_short(_segment_line(line, match.start()), reasoning):
            spans.extend(_cut_long(span, reasoning))
    return spans


def rebuild(reasoning, spans, keep):
    keep = sorted(set(keep))
    parts = []
    for n, i in enumerate(keep):
        if n:
            prev = keep[n - 1]
            gap = reasoning[spans[prev][1]:spans[i][0]]
            parts.append(gap if i == prev + 1 else "\n" if "\n" in gap else " ")
        parts.append(reasoning[spans[i][0]:spans[i][1]])
    return "".join(parts)


def _parse_example(raw):
    query_id = raw["query_id"]
    question_id, turn = query_id.rsplit("_turn", 1)
    if not question_id or not turn.isdigit():
        raise ValueError(f"Unexpected DR-Synth query ID: {query_id}")
    before, query = raw["query"].rsplit("Query:", 1)
    if "Reasoning:" not in before or not query.strip():
        raise ValueError(f"Missing reasoning/query boundary: {query_id}")
    reasoning = before.split("Reasoning:", 1)[1].strip()
    positives, negatives = raw["positive_passages"], raw["negative_passages"]
    if len(positives) != 1 or len(negatives) != 7:
        raise ValueError(f"Expected one positive and seven negatives: {query_id}")
    docs = positives + negatives
    ids, texts = [str(doc["docid"]) for doc in docs], [doc["text"] for doc in docs]
    if len(set(ids)) != 8 or any(not text.strip() for text in texts):
        raise ValueError(f"Repeated document ID or blank document: {query_id}")
    if texts[0] in texts[1:]:
        raise ValueError(f"Positive/negative document text conflict: {query_id}")
    return {"query_id": query_id, "question_id": question_id, "query": query.strip(),
            "reasoning": reasoning, "docids": ids, "documents": texts}


def prepare_pilot(path, train_examples=128, dev_examples=64, seed=42):
    """Reproduce the existing question split and sample retrieval groups."""
    with Path(path).open(encoding="utf-8") as handle:
        rows = [_parse_example(json.loads(line)) for line in handle if line.strip()]
    ids = {row["query_id"] for row in rows}
    questions = sorted({row["question_id"] for row in rows})
    if len(rows) != 5238 or len(ids) != 5238 or len(questions) != 249:
        raise ValueError("Expected the pinned 5,238-row, 249-question DR-Synth source")
    if seed != 42:
        raise ValueError("Use seed 42 to preserve the existing question split")
    random.Random(seed).shuffle(questions)
    dev_questions = set(questions[:25])
    train = [row for row in rows if row["question_id"] not in dev_questions]
    dev = [row for row in rows if row["question_id"] in dev_questions]
    if (len(train), len(dev)) != (4753, 485):
        raise ValueError("The pinned question split should contain 4,753/485 retrieval groups")
    if not 0 < train_examples <= len(train) or not 0 < dev_examples <= len(dev):
        raise ValueError("Pilot example counts must be positive and fit their source splits")
    train_selected = random.Random(seed).sample(train, train_examples)
    dev_selected = random.Random(seed + 1).sample(dev, dev_examples)
    train_gold = {row["docids"][0] for row in train}
    audit = {"source_rows": len(rows), "source_questions": len(questions),
             "full_train_rows": len(train), "full_dev_rows": len(dev),
             "full_train_questions": 224, "full_dev_questions": 25,
             "selected_train_rows": len(train_selected), "selected_dev_rows": len(dev_selected),
             "train_question_ids": sorted({row["question_id"] for row in train_selected}),
             "dev_question_ids": sorted({row["question_id"] for row in dev_selected}),
             "selected_train_query_ids": [row["query_id"] for row in train_selected],
             "selected_dev_query_ids": [row["query_id"] for row in dev_selected],
             "rows_with_duplicate_negative_text": sum(len(set(row["documents"][1:])) < 7 for row in rows),
             "selected_dev_gold_seen_in_train": sum(row["docids"][0] in train_gold for row in dev_selected),
             "seed": seed, "browsecomp_used": False,
             "negative_policy": "Retain the seven supplied slots, including repeated negative text."}
    return train_selected, dev_selected, audit


def contrastive_loss(scores, temperature=0.01):
    """Eight-way CE with the relevant document in slot zero."""
    if len(scores) != 8 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected eight scores and a finite positive temperature")
    values = [float(score) / temperature for score in scores]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Qwen returned non-finite document scores")
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values)) - values[0]


def generate_trajectory(row, score_reasonings):
    """Return greedy DROP/STOP targets; callback returns eight document scores per text.

    Actions and teacher losses have the same order: DROP each remaining sentence,
    followed by STOP. Only strictly improving removals are accepted; ties STOP.
    """
    reasoning = row["reasoning"]
    spans = split_reasoning(reasoning)
    if rebuild(reasoning, spans, range(len(spans))) != reasoning.strip():
        raise ValueError(f"Sentence reconstruction failed for {row['query_id']}")
    remaining = list(range(len(spans)))
    states, actions = [], []
    score_cache = {}
    initial_loss = None
    while True:
        texts = [rebuild(reasoning, spans, remaining[:i] + remaining[i + 1:])
                 for i in range(len(remaining))]
        current = rebuild(reasoning, spans, remaining)
        texts.append(current)
        missing = list(dict.fromkeys(text for text in texts if text not in score_cache))
        if missing:
            scores = score_reasonings(missing)
            if len(scores) != len(missing):
                raise ValueError("Qwen score count does not match deletion candidates")
            score_cache.update(zip(missing, scores, strict=True))
        losses = [contrastive_loss(score_cache[text]) for text in texts]
        n = len(remaining)
        best = min(range(n), key=losses.__getitem__) if n else n
        action = best if n and losses[best] < losses[-1] else n
        if initial_loss is None:
            initial_loss = losses[-1]
        states.append({"query_id": row["query_id"], "question_id": row["question_id"],
                       "query": row["query"], "reasoning": current,
                       "sentences": [reasoning[spans[i][0]:spans[i][1]] for i in remaining],
                       "original_indices": list(remaining), "target_action": action,
                       "teacher_losses": losses, "teacher_current_loss": losses[-1]})
        if action == n:
            actions.append({"stop": True})
            return {"states": states, "retained_indices": remaining,
                    "final_reasoning": current, "initial_loss": initial_loss,
                    "final_loss": losses[-1], "initial_sentences": len(spans),
                    "retained_sentences": len(remaining), "actions": actions}
        actions.append({"drop_index": remaining[action]})
        remaining.pop(action)
