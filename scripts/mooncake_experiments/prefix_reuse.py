# SPDX-License-Identifier: Apache-2.0
"""Measure ideal trace prefix reuse and read observed Prefill cache metrics."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from runner import gpu_ids, settings
from trace_utils import select_rows, validate_row

PROMPT_TOKEN_COUNTER = re.compile(
    r'^vllm:prompt_tokens_by_source_total\{[^}]*\bsource="([^"]+)"[^}]*\}\s+(\S+)'
)
PROMPT_SOURCES = {"local_compute", "local_cache_hit", "external_kv_transfer"}


def estimate_reuse(rows, block_tokens, prefill_count):
    """Assume earlier requests publish their full prefix blocks immediately."""
    prefixes = {}
    total = shared = same_prefill = hit_requests = 0
    for index, row in enumerate(rows):
        length = row["input_length"]
        total += length
        owner = 1 << (index % prefill_count)
        node = prefixes
        matched = False
        # vLLM recomputes at least the last prompt token on a full hit.
        lookup_blocks = (length - 1) // block_tokens
        for i, key in enumerate(row["hash_ids"][: length // block_tokens]):
            previous_owners, children = node.get(key, (0, None))
            if i < lookup_blocks and previous_owners:
                shared += block_tokens
                matched = True
                if previous_owners & owner:
                    same_prefill += block_tokens
            if children is None:
                children = {}
            node[key] = (previous_owners | owner, children)
            node = children
        hit_requests += matched
    return {
        "requests": len(rows),
        "prompt_tokens": total,
        "requests_with_prefix_hit": hit_requests,
        "shared_prefix_tokens": shared,
        "same_prefill_prefix_tokens": same_prefill,
        "shared_prefix_pct": round(100 * shared / total, 4),
        "same_prefill_prefix_pct": round(100 * same_prefill / total, 4),
        "extra_cross_prefill_pp": round(100 * (shared - same_prefill) / total, 4),
    }


def observed_reuse(run, engines):
    totals = Counter()
    for engine in engines:
        delta = Counter()
        for phase, sign in (("before", -1), ("after", 1)):
            path = run / f"metrics.{phase}.{engine}.prom"
            if not path.is_file():
                return None
            counters = Counter()
            for line in path.read_text(encoding="utf-8").splitlines():
                if match := PROMPT_TOKEN_COUNTER.match(line):
                    counters[match[1]] += sign * int(float(match[2]))
            if not PROMPT_SOURCES.issubset(counters):
                return None
            delta.update(counters)
        if any(delta[source] < 0 for source in PROMPT_SOURCES):
            return None
        totals.update(delta)
    local = totals["local_cache_hit"]
    store = totals["external_kv_transfer"]
    total = totals["local_compute"] + local + store
    if total <= 0:
        return None
    return {
        "prompt_tokens": total,
        "local_prefix_tokens": local,
        "store_prefix_tokens": store,
        "local_prefix_pct": round(100 * local / total, 4),
        "store_prefix_pct": round(100 * store / total, 4),
        "total_prefix_pct": round(100 * (local + store) / total, 4),
    }


def prefill_engines(cfg):
    if cfg["MODE"] == "single":
        return ["single0"]
    return [f"prefill{i}" for i, _ in enumerate(gpu_ids(cfg["PREFILL_GPUS"]))]


def analyze_run(run):
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    block_tokens = cfg["HASH_BLOCK_TOKENS"]
    trace = (run / "selected_trace.jsonl").read_bytes()
    rows = [
        validate_row(json.loads(line), block_tokens)
        for line in trace.splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No selected trace rows in {run}")
    engines = prefill_engines(cfg)
    return {
        "run_dir": str(run),
        "selected_trace_sha256": hashlib.sha256(trace).hexdigest(),
        "trace_offset": cfg["TRACE_OFFSET"],
        "block_tokens": block_tokens,
        "prefill_instances": len(engines),
        "ideal": estimate_reuse(rows, block_tokens, len(engines)),
        "observed_prefill": observed_reuse(run, engines),
    }


def analyze_trace(stream, cfg, scan_step):
    count = cfg["NUM_REQUESTS"]
    block_tokens = cfg["HASH_BLOCK_TOKENS"]
    prefill_count = len(prefill_engines(cfg))
    if scan_step:
        # Number only nonempty records so every reported offset can be replayed.
        stream = (line for line in stream if line.lstrip("\ufeff").strip())
    rows, stats = select_rows(
        stream,
        count=None if scan_step else count,
        offset=cfg["TRACE_OFFSET"],
        block_tokens=block_tokens,
        max_model_len=cfg["MAX_MODEL_LEN"],
        output_tokens=cfg["OUTPUT_TOKENS"],
        overlong=cfg["OVERLONG_POLICY"],
    )
    info = {
        "trace_path": cfg["TRACE_PATH"],
        "trace_offset": cfg["TRACE_OFFSET"],
        "block_tokens": block_tokens,
        "prefill_instances": prefill_count,
    }
    if not scan_step:
        trace = "".join(json.dumps(row) + "\n" for row in rows).encode()
        return {
            **info,
            "selection": stats,
            "selected_trace_sha256": hashlib.sha256(trace).hexdigest(),
            "ideal": estimate_reuse(rows, block_tokens, prefill_count),
        }

    if len(rows) < count:
        raise ValueError(f"Need {count} eligible requests to scan, got {len(rows)}")
    windows = []
    for start in range(0, len(rows) - count + 1, scan_step):
        batch = rows[start : start + count]
        windows.append(
            {
                "trace_offset": batch[0]["source_line"] - 1,
                "last_trace_record": batch[-1]["source_line"],
                **estimate_reuse(batch, block_tokens, prefill_count),
            }
        )
    windows.sort(
        key=lambda window: (
            window["extra_cross_prefill_pp"],
            window["shared_prefix_pct"],
        ),
        reverse=True,
    )
    return {
        **info,
        "window_size": count,
        "scan_step": scan_step,
        "windows_scanned": len(windows),
        "top_windows": windows[:5],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--root", type=Path, default=Path("/results"))
    parser.add_argument(
        "--scan-step", type=int, help="Window stride in eligible requests"
    )
    args = parser.parse_args()
    if args.scan_step is not None and (args.scan_step < 1 or args.run_dir is not None):
        parser.error("--scan-step requires a positive stride and raw trace input")
    try:
        if args.run_dir is not None:
            report = analyze_run(args.root / args.run_dir)
        else:
            report = analyze_trace(sys.stdin, settings(), args.scan_step)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
