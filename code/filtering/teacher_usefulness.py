"""Fixed DR-Synth document pools and known-positive ranks for teacher diagnostics."""
from __future__ import annotations

import hashlib
import json
import math
import operator
import random
from pathlib import Path


def identity(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_pool(raw_path, dev_rows, limit=4096, seed=42):
    """Include every selected group's eight documents, then sample other source texts.

    Exact text identifies documents. Reused IDs with different text remain separate
    entries; identical text under multiple IDs is one entry with ID aliases.
    """
    if not dev_rows or type(limit) is not int or limit < 1:
        raise ValueError("Supply development rows and a positive integer pool limit")
    documents, ids_to_keys = {}, {}
    source_rows = occurrences = 0
    with Path(raw_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source_rows += 1
            for doc in row["positive_passages"] + row["negative_passages"]:
                text, docid = doc["text"], str(doc["docid"])
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Source documents must contain nonblank text")
                key = identity(text)
                entry = documents.setdefault(key, {"key": key, "text": text, "docids": set()})
                entry["docids"].add(docid)
                ids_to_keys.setdefault(docid, set()).add(key)
                occurrences += 1
    mandatory = set()
    for row in dev_rows:
        if len(row["documents"]) != 8:
            raise ValueError("Each selected development group must supply eight documents")
        mandatory.update(identity(text) for text in row["documents"])
    missing = mandatory - documents.keys()
    if missing:
        raise ValueError("A mandatory development document is absent from the pinned source")
    if len(mandatory) > limit:
        raise ValueError("Pool limit is smaller than the mandatory development document set")
    remaining = sorted(documents.keys() - mandatory)
    sampled = random.Random(seed).sample(remaining, min(limit - len(mandatory), len(remaining)))
    keys = sorted(mandatory | set(sampled))
    pool = [{"key": key, "text": documents[key]["text"],
             "docids": sorted(documents[key]["docids"])} for key in keys]
    conflicts = sorted(docid for docid, values in ids_to_keys.items() if len(values) > 1)
    audit = {"source_rows": source_rows, "source_document_occurrences": occurrences,
             "unique_texts": len(documents), "unique_docids": len(ids_to_keys),
             "docids_with_multiple_texts": len(conflicts), "conflicting_docids": conflicts,
             "texts_with_multiple_docids": sum(len(doc["docids"]) > 1 for doc in documents.values()),
             "mandatory_documents": len(mandatory), "sampled_documents": len(sampled),
             "pool_documents": len(pool), "requested_limit": limit, "seed": seed,
             "pool_keys_sha256": identity(json.dumps(keys, separators=(",", ":"))),
             "pool_identity": "SHA256 of exact UTF-8 text; document IDs are aliases",
             "relevance_scope": "Known-positive rank only; other pool documents are unjudged"}
    return pool, audit


def group_model_inputs(documents, tokenize):
    """Collapse texts with identical truncated token IDs before embedding/ranking."""
    representatives, input_indices, key_to_index = [], {}, {}
    for doc in documents:
        tokens = tuple(tokenize(doc["text"]))
        index = input_indices.get(tokens)
        if index is None:
            index = len(representatives)
            input_indices[tokens] = index
            representatives.append(doc)
        key_to_index[doc["key"]] = index
    return representatives, key_to_index, {
        "raw_documents": len(documents), "unique_model_inputs": len(representatives),
        "documents_collapsed": len(documents) - len(representatives),
        "identity": "Exact truncated token-ID sequence; first pool entry is representative"}


def rank_positive(scores, positive_index):
    """Rank a known positive with pessimistic ties; no other relevance is assumed."""
    try:
        positive_index = operator.index(positive_index)
    except TypeError as error:
        raise ValueError("The positive index must be an integer") from error
    values = [float(value) for value in scores]
    if not 0 <= positive_index < len(values) or not all(math.isfinite(value) for value in values):
        raise ValueError("Supply finite document scores and an in-range positive index")
    positive = values[positive_index]
    return 1 + sum(index != positive_index and value >= positive
                   for index, value in enumerate(values))
