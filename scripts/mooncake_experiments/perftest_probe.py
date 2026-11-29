# SPDX-License-Identifier: Apache-2.0
"""Run bounded native verbs cases independently of Mooncake and model inference."""

import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from diagnose import log_excerpt
from runner import Supervisor, gpu_snapshot, write_json

BINARY = "/opt/vllm-rdma-diag/perftest-26.07.8/ib_write_bw"


def configuration(env):
    result = {
        name: env.get(name, default)
        for name, default in {
            "RUN_DIR": "",
            "SOURCE_COMMIT": "unknown",
            "SINGLE_GPU": "3",
            "STORE_DEVICE": "mlx5_2",
            "PERFTEST_GPU_UUID": "",
            "PERFTEST_GID_INDEX": "",
        }.items()
    }
    for name, default, minimum in (
        ("PERFTEST_BASE_PORT", 18515, 1),
        ("PERFTEST_IB_PORT", 1, 1),
        ("PERFTEST_SIZE", 65536, 1),
        ("PERFTEST_ITERS", 100, 100),
        ("GPU_BUSY_MIB", 512, 1),
    ):
        result[name] = int(env.get(name, default))
        if result[name] < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
    if result["PERFTEST_BASE_PORT"] + 2 >= 65536:
        raise ValueError("PERFTEST_BASE_PORT must leave room for three TCP ports")
    if result["PERFTEST_GID_INDEX"]:
        index = int(result["PERFTEST_GID_INDEX"])
        if index < 0:
            raise ValueError("PERFTEST_GID_INDEX must be nonnegative")
        result["PERFTEST_GID_INDEX"] = str(index)
    timeout = float(env.get("PERFTEST_CASE_TIMEOUT", "60"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("PERFTEST_CASE_TIMEOUT must be finite and positive")
    result["PERFTEST_CASE_TIMEOUT"] = timeout
    return result


def case_plan(cfg):
    cases = []
    for offset, (name, gpu_flags) in enumerate(
        (
            ("cpu", []),
            ("gpu_peermem", ["--use_cuda=0"]),
            ("gpu_dmabuf", ["--use_cuda=0", "--use_cuda_dmabuf"]),
        )
    ):
        port = cfg["PERFTEST_BASE_PORT"] + offset
        command = [
            BINARY,
            "-d",
            cfg["STORE_DEVICE"],
            "-i",
            str(cfg["PERFTEST_IB_PORT"]),
            "-p",
            str(port),
            "-s",
            str(cfg["PERFTEST_SIZE"]),
            "-n",
            str(cfg["PERFTEST_ITERS"]),
            "-t",
            "32",
            "-I",
            "0",
            "-F",
            "--report_gbits",
            *gpu_flags,
        ]
        if cfg["PERFTEST_GID_INDEX"]:
            command += ["-x", cfg["PERFTEST_GID_INDEX"]]
        cases.append(
            {
                "name": name,
                "port": port,
                "server": command,
                "client": [*command, "127.0.0.1"],
                "cuda_visible_devices": "0" if gpu_flags else "",
            }
        )
    return cases


def port_is_listening(port, tables=None):
    # Do not connect as a readiness probe: perftest accepts one handshake client.
    tables = tables or (Path("/proc/net/tcp"), Path("/proc/net/tcp6"))
    for path in tables:
        if path.is_file():
            for line in path.read_text().splitlines()[1:]:
                fields = line.split()
                if (
                    len(fields) > 3
                    and fields[3] == "0A"
                    and int(fields[1].rsplit(":", 1)[1], 16) == port
                ):
                    return True
    return False


def run_case(cfg, case, run):
    supervisor = Supervisor(run)
    name = case["name"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": case["cuda_visible_devices"]}
    result = {
        "name": name,
        "status": "FAIL",
        "stage": "server_start",
        "data_verified": False,
    }
    deadline = time.monotonic() + cfg["PERFTEST_CASE_TIMEOUT"]
    try:
        supervisor.start(f"perftest.{name}.server", case["server"], env)
        server = supervisor.children[-1][1]
        while not port_is_listening(case["port"]):
            if server.poll() is not None:
                raise RuntimeError(
                    f"Server exited before listening: {server.returncode}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Server readiness timeout")
            time.sleep(0.1)
        result["stage"] = "transfer"
        supervisor.start(f"perftest.{name}.client", case["client"], env)
        client = supervisor.children[-1][1]
        while True:
            codes = {"server": server.poll(), "client": client.poll()}
            if any(code not in (None, 0) for code in codes.values()):
                raise RuntimeError(f"Perftest transfer failed: {codes}")
            if all(code is not None for code in codes.values()):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Perftest transfer timeout")
            time.sleep(0.1)
        output = (run / f"perftest.{name}.client.log").read_text(errors="replace")
        row = re.search(rf"^\s*{cfg['PERFTEST_SIZE']}\s+\d+\s+", output, re.MULTILINE)
        if not row:
            raise RuntimeError("Perftest exited without a completed result row")
        result.update(status="PASS", stage="complete", exit_codes=codes)
    except (RuntimeError, TimeoutError) as exc:
        result["error"] = str(exc)
    finally:
        supervisor.stop()
    print(
        f"{name}: {result['status']}"
        + (f" ({result['error']})" if "error" in result else ""),
        flush=True,
    )
    if result["status"] != "PASS":
        for side in ("client", "server"):
            path = run / f"perftest.{name}.{side}.log"
            print(f"=== {path.name} ===\n{log_excerpt(path)}", flush=True)
    return result


def experiment(cfg):
    run = Path(cfg["RUN_DIR"])
    gpu = cfg["PERFTEST_GPU_UUID"]
    if not gpu.startswith("GPU-"):
        raise ValueError("Run perftest.sh to restrict the diagnostic to one GPU UUID")
    state = gpu_snapshot([gpu])
    write_json(run / "gpus.before.json", state)
    if not state or any(int(item["used_mib"]) >= cfg["GPU_BUSY_MIB"] for item in state):
        raise RuntimeError("Selected GPU is busy; native test not started")
    cases = case_plan(cfg)
    for case in cases:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("0.0.0.0", case["port"]))
    write_json(run / "plan.json", cases)
    environment = subprocess.run(
        ["nvidia-smi", "-q", "-i", gpu], capture_output=True, text=True, timeout=15
    )
    (run / "gpu.details.txt").write_text(environment.stdout + environment.stderr)
    results = []
    summary = {
        "status": "RUNNING",
        "cases": results,
        "physical_gpu": cfg["SINGLE_GPU"],
        "gpu_uuid": gpu,
        "scope": "single-host same-NIC verbs loopback; both GPU peers use the "
        "same selected GPU; completions only, no byte validation; "
        "diagnostic userspace libraries may differ from the source",
    }
    for case in cases:
        if results and results[0]["status"] != "PASS":
            results.append(
                {
                    "name": case["name"],
                    "status": "SKIPPED",
                    "reason": "Native CPU baseline failed",
                }
            )
        else:
            results.append(run_case(cfg, case, run))
        write_json(run / "summary.json", summary)
    summary["status"] = (
        "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    )
    write_json(run / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if summary["status"] != "PASS":
        raise RuntimeError("Native RDMA cases failed; inspect per-case results")


def main():
    cfg = configuration(os.environ)
    run = Path(cfg["RUN_DIR"])
    if not run.is_dir():
        raise ValueError("Result directory must be created by perftest.sh")
    write_json(run / "config.json", cfg)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        experiment(cfg)
    except BaseException as exc:
        write_json(
            run / "failure.json", {"type": type(exc).__name__, "error": str(exc)}
        )
        path = run / "summary.json"
        summary = json.loads(path.read_text()) if path.is_file() else {}
        summary.update(status="FAIL", error=str(exc))
        write_json(path, summary)
        raise


if __name__ == "__main__":
    main()
