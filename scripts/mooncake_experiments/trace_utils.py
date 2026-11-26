# SPDX-License-Identifier: Apache-2.0
"""Mooncake JSONL validation and deterministic, prefix-preserving token replay."""

import hashlib
import json
import math
import random
from collections import OrderedDict


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def validate_row(row, block_tokens=512):
    if not isinstance(row, dict):
        raise ValueError("Each trace line must be a JSON object")
    length = positive_int(row.get("input_length"), "input_length")
    positive_int(row.get("output_length"), "output_length")
    timestamp = row.get("timestamp")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise ValueError("timestamp must be numeric")
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("timestamp must be finite and non-negative")
    hashes = row.get("hash_ids")
    expected = math.ceil(length / block_tokens)
    if not isinstance(hashes, list) or len(hashes) != expected:
        raise ValueError(
            f"input_length={length} requires {expected} hash_ids "
            f"at block size {block_tokens}; got {hashes!r}"
        )
    if any(isinstance(h, bool) or not isinstance(h, (int, str)) for h in hashes):
        raise ValueError("hash_ids must contain only integer or string IDs")
    return row


def select_rows(
    stream,
    *,
    count,
    offset=0,
    block_tokens=512,
    max_model_len=32768,
    output_tokens=0,
    overlong="skip",
):
    rows = []
    stats = {"scanned": 0, "offset_skipped": 0, "overlong_skipped": 0}
    previous = None
    for line_number, line in enumerate(stream, 1):
        line = line.lstrip("\ufeff").strip()
        if not line:
            continue
        try:
            row = validate_row(json.loads(line), block_tokens)
            timestamp = row["timestamp"]
            if previous is not None and timestamp < previous:
                raise ValueError("timestamps must be non-decreasing")
            previous = timestamp
            stats["scanned"] += 1
            if stats["scanned"] <= offset:
                stats["offset_skipped"] += 1
                continue
            actual_output = output_tokens or row["output_length"]
            if row["input_length"] + actual_output > max_model_len:
                if overlong == "error":
                    raise ValueError("input + output exceeds MAX_MODEL_LEN")
                stats["overlong_skipped"] += 1
                continue
            rows.append(
                {
                    **row,
                    "source_line": line_number,
                    "effective_output_length": actual_output,
                }
            )
            if len(rows) == count:
                break
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Trace line {line_number}: {exc}") from exc
    if not rows:
        raise ValueError("No usable requests selected; check trace and length limits")
    stats["selected"] = len(rows)
    stats["requested"] = count
    stats["input_tokens"] = sum(row["input_length"] for row in rows)
    stats["output_tokens"] = sum(row["effective_output_length"] for row in rows)
    stats["max_input_tokens"] = max(row["input_length"] for row in rows)
    return rows, stats


class TokenBuilder:
    def __init__(
        self,
        vocabulary,
        special_ids=(),
        *,
        seed=42,
        block_tokens=512,
        cache_blocks=8192,
    ):
        special = set(special_ids)
        self.vocabulary = sorted(set(vocabulary) - special)
        if len(self.vocabulary) < 2:
            raise ValueError("Tokenizer must provide at least two ordinary token IDs")
        self.seed = seed
        self.block_tokens = block_tokens
        self.cache_blocks = cache_blocks
        self.cache = OrderedDict()

    def block(self, hash_id):
        key = json.dumps([self.seed, hash_id], separators=(",", ":"))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        digest = hashlib.sha256(key.encode()).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        tokens = rng.choices(self.vocabulary, k=self.block_tokens)
        self.cache[key] = tokens
        if len(self.cache) > self.cache_blocks:
            self.cache.popitem(last=False)
        return tokens

    def prompt(self, row):
        # Generate the whole block, then slice: a partial last block has exactly
        # the same token prefix as a later, full occurrence of that hash ID.
        tokens = []
        for hash_id in row["hash_ids"]:
            tokens.extend(self.block(hash_id))
        return tokens[: row["input_length"]]


def scheduled_offsets(
    rows, *, mode="trace", timestamp_multiplier=0.001, time_scale=1.0, request_rate=1.0
):
    if mode == "rate":
        return [i / request_rate for i in range(len(rows))]
    first = rows[0]["timestamp"]
    return [
        (row["timestamp"] - first) * timestamp_multiplier * time_scale for row in rows
    ]


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)
