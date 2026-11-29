# SPDX-License-Identifier: Apache-2.0
"""Isolate CPU/GPU Store buffer transfers from model loading and vLLM."""

import argparse
import importlib.metadata
import json
import math
import os
import platform
import signal
import socket
import sys
import time
from pathlib import Path

from diagnose import TRANSPORT_ERRORS
from runner import (
    Supervisor,
    check_tcp_ports,
    engine_plan,
    gpu_snapshot,
    master_command,
    settings,
    write_json,
)


def transfer_buffers(store, key, sources, destinations, sizes, replication, before):
    before("put")
    put = store.batch_put_from_multi_buffers([key], [sources], [sizes], replication)
    if put != [0]:
        raise RuntimeError(f"batch_put_from_multi_buffers returned {put}")
    before("exists")
    exists = store.batch_is_exist([key])
    if exists != [1]:
        raise RuntimeError(f"batch_is_exist returned {exists}")
    before("get")
    get = store.batch_get_into_multi_buffers([key], [destinations], [sizes])
    if get != [sum(sizes)]:
        raise RuntimeError(f"batch_get_into_multi_buffers returned {get}")
    return {"put": put, "exists": exists, "get": get}


def worker(cfg):
    import torch
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig

    run = Path(cfg["RUN_DIR"])
    state = {"stage": "store_setup", "completed": [], "status": "RUNNING"}

    def checkpoint(stage):
        state["stage"] = stage
        write_json(run / "probe.progress.json", state)
        print(f"Stage: {stage}", flush=True)

    checkpoint("store_setup")
    store = MooncakeDistributedStore()
    # Match the connector's embedded Store topology with much smaller pools.
    result = store.setup(
        cfg["HOST_IP"],
        "P2PHANDSHAKE",
        64 * 1024**2,
        16 * 1024**2,
        "rdma",
        cfg["STORE_DEVICE"],
        f"127.0.0.1:{cfg['MASTER_PORT']}",
    )
    if result != 0:
        raise RuntimeError(f"Store setup returned {result}")
    buffers = []
    replication = ReplicateConfig()
    try:
        expected = (torch.arange(1024**2, dtype=torch.int64) % 251).to(torch.uint8)
        for device in ("cpu", "cuda:0"):
            label = "CPU" if device == "cpu" else "GPU"
            checkpoint(f"{label}_allocation")
            if label == "GPU":
                torch.cuda.set_device(0)
                state["cuda"] = {
                    "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
                    "device_name": torch.cuda.get_device_name(0),
                    "torch": torch.__version__,
                }
            source = expected.to(device).clone()
            target = torch.zeros_like(source)
            buffers.extend((source, target))
            if label == "GPU":
                torch.cuda.synchronize()
            checkpoint(f"{label}_register")
            for tensor in (source, target):
                result = store.register_buffer(tensor.data_ptr(), tensor.numel())
                if result != 0:
                    raise RuntimeError(f"{label} register_buffer returned {result}")
            # Include a scatter/gather case like the connector's multi-buffer API.
            for size, segments in ((65536, 1), (1024**2, 2)):
                case = f"{label}_roundtrip_{size}_{segments}_buffers"
                step = size // segments
                offsets = list(range(0, size, step))
                result = transfer_buffers(
                    store,
                    f"{run.name}-{label}-{size}",
                    [source.data_ptr() + offset for offset in offsets],
                    [target.data_ptr() + offset for offset in offsets],
                    [step] * segments,
                    replication,
                    lambda operation, case=case: checkpoint(f"{case}_{operation}"),
                )
                if label == "GPU":
                    torch.cuda.synchronize()
                if not torch.equal(target[:size].cpu(), expected[:size]):
                    raise RuntimeError(f"{label} readback differs from source")
                state["completed"].append(
                    {
                        "device": label,
                        "bytes": size,
                        "segments": segments,
                        **result,
                        "byte_verification": "PASS",
                    }
                )
                write_json(run / "probe.progress.json", state)
                print(f"PASS: {label} {size} bytes, {segments} buffer(s)", flush=True)
        state.update(status="PASS", stage="complete")
        write_json(run / "probe.progress.json", state)
    finally:
        store.close()
        # Release registered allocations only after the native Store is closed.
        buffers.clear()


def supervise(cfg, timeout):
    run = Path(cfg["RUN_DIR"])
    if cfg["STORE_PROTOCOL"] != "rdma":
        raise ValueError("--probe-store requires STORE_PROTOCOL=rdma")
    # Validate exactly one physical GPU. The parent never creates a CUDA context.
    engines, _ = engine_plan({**cfg, "MODE": "single"})
    gpu = engines[0]["gpu"]
    snapshot = gpu_snapshot([gpu])
    write_json(run / "gpus.before.json", snapshot)
    if any(int(item["used_mib"]) >= cfg["GPU_BUSY_MIB"] for item in snapshot):
        raise RuntimeError(f"Selected GPU {gpu} is busy; see gpus.before.json")
    if not list(Path("/dev/infiniband").glob("uverbs*")):
        raise RuntimeError("No RDMA uverbs devices in container")
    check_tcp_ports(cfg, [], run / "ports.json")
    environment = {
        name: os.getenv(name)
        for name in (
            "WITH_NVIDIA_PEERMEM",
            "MC_TE_FILTERS",
            "MC_USE_TENT",
            "MC_CUSTOM_TOPO_JSON",
            "PYTORCH_CUDA_ALLOC_CONF",
            "PYTORCH_ALLOC_CONF",
        )
    }
    driver = Path("/proc/driver/nvidia/version")
    modules = Path("/proc/modules")
    write_json(
        run / "probe.environment.json",
        {
            "kernel": platform.release(),
            "environment": environment,
            "driver": driver.read_text() if driver.is_file() else None,
            "peer_memory_modules": [
                line
                for line in modules.read_text().splitlines()
                if line.startswith(("nvidia_peermem ", "nv_peer_mem "))
            ]
            if modules.is_file()
            else [],
            "mooncake": importlib.metadata.version("mooncake-transfer-engine"),
        },
    )
    supervisor = Supervisor(run)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    if cfg["MC_TE_FILTERS"]:
        env["MC_TE_FILTERS"] = cfg["MC_TE_FILTERS"]
    else:
        env.pop("MC_TE_FILTERS", None)
    deadline = time.monotonic() + timeout
    try:
        supervisor.start("master", master_command(cfg), env)
        while True:
            supervisor.check()
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Store probe deadline exceeded while starting Master"
                )
            try:
                with socket.create_connection(
                    ("127.0.0.1", cfg["MASTER_PORT"]), timeout=1
                ):
                    break
            except OSError:
                time.sleep(0.25)
        supervisor.start(
            "probe",
            [sys.executable, "-u", "-B", __file__, "worker"],
            {**env, "CUDA_VISIBLE_DEVICES": gpu},
        )
        child = supervisor.children[-1][1]
        while child.poll() is None:
            master = supervisor.children[0][1]
            if master.poll() is not None:
                raise RuntimeError(f"Master exited with code {master.returncode}")
            log = (run / "probe.log").read_text(errors="replace")
            error = TRANSPORT_ERRORS.search(log)
            if error:
                raise RuntimeError(f"Store probe transport failure: {error.group()}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Store probe deadline exceeded; inspect last stage")
            time.sleep(0.25)
        if child.returncode != 0:
            raise RuntimeError(f"Store probe exited with code {child.returncode}")
        progress = json.loads((run / "probe.progress.json").read_text())
        log = (run / "probe.log").read_text(errors="replace")
        if progress["status"] != "PASS" or TRANSPORT_ERRORS.search(log):
            raise RuntimeError(
                "Store probe did not pass transfer and data verification"
            )
        progress["scope"] = (
            "same-host embedded Store; not cross-node bandwidth validation"
        )
        write_json(run / "summary.json", progress)
        print(json.dumps(progress, indent=2), flush=True)
    finally:
        supervisor.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "worker"))
    args = parser.parse_args()
    cfg = settings()
    if args.action == "worker":
        worker(cfg)
        return
    timeout = float(os.getenv("PROBE_TIMEOUT", "90"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("PROBE_TIMEOUT must be finite and positive")
    run = Path(cfg["RUN_DIR"])
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "config.json", cfg)
    (run / "runner.pid").write_text(str(os.getpid()))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        supervise(cfg, timeout)
    except BaseException as exc:
        write_json(
            run / "failure.json", {"type": type(exc).__name__, "error": str(exc)}
        )
        write_json(run / "summary.json", {"status": "FAIL", "error": str(exc)})
        from diagnose import report

        print(report(run), flush=True)
        raise
    finally:
        (run / "runner.pid").unlink(missing_ok=True)
        print(f"Store probe ended; logs retained at {run}", flush=True)


if __name__ == "__main__":
    main()
