# SPDX-License-Identifier: Apache-2.0
"""Read a compact experiment report without loading models or replaying requests."""

import argparse
import json
import os
import re
from collections import deque
from pathlib import Path

TRANSPORT_ERRORS = re.compile(
    r"local protection\s*error|transport retry counter exceeded|all rails failed",
    re.IGNORECASE,
)
ERRORS = re.compile(
    r"Traceback|AssertionError|\bERROR\b|(?:^|\s)E\d{4}\s|"
    r"local protection\s*error|transport retry counter exceeded|"
    r"out of memory|device-side assert|segmentation fault",
    re.IGNORECASE,
)
RUN_NAME = re.compile(r"\d{8}T\d{6}Z-(?:pd|single|store-probe|rdma)-\d+")


def latest_run(root):
    runs = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir() and RUN_NAME.fullmatch(path.name)
        ),
        key=lambda path: path.name,
    )
    attempted = [
        path
        for path in runs
        if any(
            (path / name).exists()
            for name in (
                "ports.json",
                "runner.pid",
                "master.log",
                "failure.json",
                "summary.json",
            )
        )
    ]
    candidates = attempted or runs
    if not candidates:
        raise ValueError(f"No experiment run directories found under {root}")
    return candidates[-1]


def log_excerpt(path, after=64):
    if not path.is_file():
        return "Log not generated"
    before, tail = deque(maxlen=4), deque(maxlen=6)
    excerpt, remaining = [], 0
    with path.open(errors="replace") as file:
        for number, line in enumerate(file, 1):
            # Master heartbeats contain thousands of characters but no request
            # traceback. Keep them in the original file, not the compact report.
            if (
                "Master Admin Metrics:" in line
                or "Requests (Success/Total per sec)" in line
            ):
                continue
            entry = f"{number}: {line.rstrip()[:1000]}"
            tail.append(entry)
            if not excerpt and ERRORS.search(line):
                excerpt = [*before, entry]
                remaining = after
            elif remaining:
                excerpt.append(entry)
                remaining -= 1
                if not remaining:
                    break
            before.append(entry)
    if excerpt:
        return "First error context:\n" + "\n".join(excerpt)
    return "No error matched; last non-heartbeat lines:\n" + "\n".join(tail)


def report(run):
    output = [f"Run directory: {run}"]
    for name in (
        "failure.json",
        "summary.json",
        "probe.progress.json",
        "probe.environment.json",
        "trace_summary.json",
    ):
        path = run / name
        if path.is_file():
            text = path.read_text(errors="replace")
            output += [f"=== {name} ===", text[:5000]]
    config = run / "config.json"
    if config.is_file():
        cfg = json.loads(config.read_text())
        keys = (
            "MODE",
            "SINGLE_GPU",
            "PREFILL_GPUS",
            "DECODE_GPUS",
            "USE_VLLM_DEFAULTS",
            "STORE_SEGMENT_SIZE",
            "DECODE_STORE_SEGMENT_SIZE",
            "STORE_DEVICE",
            "DECODE_RDMA_DEVICE",
            "MC_TE_FILTERS",
            "WITH_NVIDIA_PEERMEM",
            "MAX_CONCURRENCY",
            "SOURCE_COMMIT",
        )
        output += [
            "=== Selected configuration ===",
            json.dumps({key: cfg[key] for key in keys if key in cfg}, indent=2),
        ]
    requests = run / "requests.jsonl"
    if requests.is_file():
        counts, examples = {}, []
        for line in requests.read_text(errors="replace").splitlines():
            try:
                result = json.loads(line)
            except ValueError:
                continue
            status = result.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
            if status != "ok" and len(examples) < 2:
                examples.append(
                    {
                        key: result[key]
                        for key in ("index", "status", "source_line", "error")
                        if key in result
                    }
                )
        output += [
            "=== Requests ===",
            json.dumps({"counts": counts, "errors": examples}),
        ]
    logs = sorted(
        [
            *run.glob("prefill*.log"),
            *run.glob("decode*.log"),
            *run.glob("single*.log"),
            *run.glob("probe.log"),
            *run.glob("perftest.*.client.log"),
        ]
    )
    if not logs:
        output.append(
            "No component logs were generated; check failure.json/startup stage."
        )
    for path in [*logs[:4], run / "master.log"]:
        output += [f"=== {path.name} ===", log_excerpt(path)]
    if not logs and (run / "build.log").is_file():
        output += ["=== build.log ===", log_excerpt(run / "build.log")]
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(os.getenv("RESULT_ROOT", "/results"))
    )
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    try:
        run = args.run_dir or latest_run(args.root)
        if not run.is_dir():
            raise ValueError(f"Run directory does not exist: {run}")
        print(report(run))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
